"""Single-perspective Gymnasium façade over a paired PPO-A/PPO-B rally."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike, NDArray

from volleyball_rl import params
from volleyball_rl.geometry import Team
from volleyball_rl.paired_match import (
    ACTION_DIM,
    OBSERVATION_DIM,
    OBSERVATION_INDEX_MAP,
    PairedTeamMatch,
    PPOIdentity,
    RandomTeamAgentAdapter,
    RewardComponents,
    TeamAgentAdapter,
)


class Volleyball3v3TeamEnv(gym.Env[NDArray[np.float32], NDArray[np.float32]]):
    """Expose one PPO identity while a frozen adapter supplies the other.

    A reset begins in whichever formation phase belongs to the controlled identity.
    Opponent-only setup phases are resolved automatically. A setup step consumes no
    simulator time. Rally actions are held for exactly
    ``PPO_DECISION_INTERVAL_SECONDS`` unless the rally ends first.
    """

    metadata: ClassVar[dict[str, object]] = {
        "render_modes": ["human"],
        "render_fps": 60,
    }

    def __init__(
        self,
        *,
        controlled_identity: PPOIdentity,
        opponent_adapter: TeamAgentAdapter,
        render_mode: str | None = None,
        opponent_deterministic: bool = False,
        base_seed: int = 0,
        reset_position_jitter: float = params.PPO_START_POSITION_JITTER,
        randomize_learner_side: bool = True,
    ) -> None:
        super().__init__()
        if controlled_identity not in {"ppo_a", "ppo_b"}:
            raise ValueError("controlled_identity must be 'ppo_a' or 'ppo_b'")
        if render_mode not in {None, "human"}:
            raise ValueError("render_mode must be None or 'human'")
        self.controlled_identity = controlled_identity
        self.opponent_identity: PPOIdentity = (
            "ppo_b" if controlled_identity == "ppo_a" else "ppo_a"
        )
        self.opponent_adapter = opponent_adapter
        self.opponent_deterministic = bool(opponent_deterministic)
        self.render_mode = render_mode
        self.base_seed = int(base_seed)
        self.randomize_learner_side = bool(randomize_learner_side)
        self.match = PairedTeamMatch(reset_position_jitter=reset_position_jitter)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBSERVATION_DIM,), dtype=np.float32
        )
        self._renderer: Any | None = None
        self._has_reset = False
        self._episode_seed = self.base_seed
        self._episode_id = -1

    @property
    def observation_index_map(self) -> dict[str, tuple[int, int, str]]:
        return dict(OBSERVATION_INDEX_MAP)

    def _opponent_action(self) -> NDArray[np.float32]:
        observation = self.match.observation(self.opponent_identity)
        return np.asarray(
            self.opponent_adapter.predict(
                observation, deterministic=self.opponent_deterministic
            ),
            dtype=np.float32,
        )

    def _advance_opponent_setup(self) -> None:
        while self.match.current_setup_actor == self.opponent_identity:
            self.match.apply_setup_action(
                self.opponent_identity, self._opponent_action()
            )

    def _info(
        self, reward_components: RewardComponents | None = None
    ) -> dict[str, object]:
        components = (
            RewardComponents() if reward_components is None else reward_components
        )
        opponent_id = getattr(self.opponent_adapter, "opponent_id", "unspecified")
        opponent_type = getattr(
            self.opponent_adapter, "opponent_type", "unspecified"
        )
        opponent_snapshot_epoch = getattr(
            self.opponent_adapter, "opponent_snapshot_epoch", None
        )
        controlled_team = self.match.identity_to_team[self.controlled_identity]
        interception = self.match.interception_assignment(controlled_team)
        events = self.match.simulator.event_log
        controlled_contacts = [
            event
            for event in events
            if event.get("event") == "contact"
            and event.get("team") == controlled_team.value
        ]
        won = self.match.simulator.rally_winner is controlled_team
        lost = (
            self.match.simulator.rally_winner is not None
            and self.match.simulator.rally_winner is not controlled_team
        )
        return {
            "identity": self.controlled_identity,
            "opponent_identity": self.opponent_identity,
            "physical_team": self.match.identity_to_team[
                self.controlled_identity
            ].value,
            "opponent_physical_team": self.match.identity_to_team[
                self.opponent_identity
            ].value,
            "initial_receiving_identity": self.match.initial_receiving_identity,
            "phase": self.match.phase.value,
            "setup_order": list(self.match.setup_order),
            "reward_components": components.as_dict(),
            "simulator_time": self.match.simulator.time,
            "termination_reason": self.match.simulator.termination_reason,
            "physics_substeps": self.match.last_interval_substeps,
            "episode_id": self._episode_id,
            "learner_side": controlled_team.value,
            "opponent_id": opponent_id,
            "opponent_type": opponent_type,
            "opponent_snapshot_epoch": opponent_snapshot_epoch,
            "interception_assist_active": interception is not None,
            "designated_receiver": (
                None if interception is None else interception.player_id
            ),
            "interception_target": (
                None if interception is None else interception.target.tolist()
            ),
            "interception_estimated_travel_time": (
                None
                if interception is None
                else interception.estimated_travel_time
            ),
            "points_scored": int(won),
            "points_conceded": int(lost),
            "successful_contacts": len(controlled_contacts),
            "successful_passes": sum(
                event.get("action_type") == "controlled_pass"
                for event in controlled_contacts
            ),
            "successful_attacks": sum(
                event.get("action_type") == "attack"
                for event in controlled_contacts
            ),
            "illegal_contacts": sum(
                event.get("event") == "fault"
                and event.get("offending_team") == controlled_team.value
                for event in events
            ),
            "balls_landing_in_court": sum(
                event.get("event") == "ball_landed"
                and bool(event.get("in_bounds", False))
                for event in events
            ),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, object]]:
        super().reset(seed=seed)
        if seed is None:
            if not self._has_reset:
                episode_seed = self.base_seed
            else:
                episode_seed = int(self.np_random.integers(0, np.iinfo(np.int32).max))
        else:
            episode_seed = int(seed)
        self._episode_seed = episode_seed
        self._has_reset = True
        self._episode_id += 1
        self.opponent_adapter.reset(episode_seed + 1)
        options = options or {}
        forced_receiving = options.get("initial_receiving_team")
        legacy_forced_serving = options.get("serving_team")
        if forced_receiving is not None and legacy_forced_serving is not None:
            raise ValueError(
                "Specify initial_receiving_team, not both it and legacy serving_team"
            )
        forced_mapping = options.get("identity_to_team")
        if forced_mapping is None and not self.randomize_learner_side:
            forced_mapping = {"ppo_a": Team.A, "ppo_b": Team.B}
        if forced_mapping is not None:
            forced_mapping = {
                identity: Team(team) for identity, team in forced_mapping.items()
            }
        self.match.reset(
            seed=episode_seed,
            initial_receiving_team=forced_receiving,
            serving_team=legacy_forced_serving,
            identity_to_team=forced_mapping,
        )
        self._advance_opponent_setup()
        observation = self.match.observation(self.controlled_identity)
        if self.render_mode == "human":
            self.render()
        return observation, self._info()

    def step(
        self, action: ArrayLike
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, object]]:
        value = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(value):
            if value.shape != self.action_space.shape or not np.isfinite(value).all():
                raise ValueError("Action must be a finite 9-value vector")
            value = np.clip(value, -1.0, 1.0).astype(np.float32)

        if self.match.done:
            raise RuntimeError("step() called after episode end; call reset()")

        if self.match.current_setup_actor is not None:
            if self.match.current_setup_actor != self.controlled_identity:
                raise RuntimeError("Opponent setup was not advanced before step")
            self.match.apply_setup_action(self.controlled_identity, value)
            self._advance_opponent_setup()
            observation = self.match.observation(self.controlled_identity)
            if self.render_mode == "human":
                self.render()
            return observation, 0.0, False, False, self._info()

        result = self.match.step_interval(
            {
                self.controlled_identity: value,
                self.opponent_identity: self._opponent_action(),
            }
        )
        components = self.match.last_reward_components[self.controlled_identity]
        if self.render_mode == "human":
            self.render()
        return (
            result.observations[self.controlled_identity],
            float(result.rewards[self.controlled_identity]),
            result.terminated,
            result.truncated,
            {**result.infos[self.controlled_identity], **self._info(components)},
        )

    def render(self) -> None:
        if self.render_mode != "human":
            return
        if self._renderer is None:
            from volleyball_rl.rendering import PygameRenderer

            self._renderer = PygameRenderer()
        self._renderer.poll()
        self._renderer.draw(self.match.simulator, {})

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.match.close()


def make_paired_vector_env(
    opponent_factory: Callable[[int], TeamAgentAdapter],
    *,
    controlled_identity: PPOIdentity = "ppo_a",
    n_envs: int = params.PPO_N_ENVS,
    seed: int = 0,
    use_subprocess: bool | None = None,
    reset_position_jitter: float = params.PPO_START_POSITION_JITTER,
    randomize_learner_side: bool = True,
) -> Any:
    """Create isolated SB3 vector workers with one opponent instance and seed each."""

    if n_envs <= 0:
        raise ValueError("n_envs must be positive")
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    def factory(rank: int) -> Callable[[], Volleyball3v3TeamEnv]:
        def make() -> Volleyball3v3TeamEnv:
            return Volleyball3v3TeamEnv(
                controlled_identity=controlled_identity,
                opponent_adapter=opponent_factory(rank),
                base_seed=seed + rank,
                reset_position_jitter=reset_position_jitter,
                randomize_learner_side=randomize_learner_side,
            )

        return make

    constructors = [factory(rank) for rank in range(n_envs)]
    selected_subprocess = n_envs >= 8 if use_subprocess is None else use_subprocess
    vector_env = (
        SubprocVecEnv(constructors)
        if selected_subprocess
        else DummyVecEnv(constructors)
    )
    vector_env.seed(seed)
    return vector_env


def make_random_diagnostic_vector_env(
    *,
    controlled_identity: PPOIdentity = "ppo_a",
    n_envs: int = params.PPO_N_ENVS,
    seed: int = 0,
) -> Any:
    """Convenience factory for validation only; never use as a training curriculum."""

    return make_paired_vector_env(
        lambda rank: RandomTeamAgentAdapter(seed + 10_000 + rank),
        controlled_identity=controlled_identity,
        n_envs=n_envs,
        seed=seed,
        use_subprocess=False,
    )
