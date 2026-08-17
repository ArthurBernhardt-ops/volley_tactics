"""Policy matchup orchestration, statistics, and optional JSONL trajectories."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np

from volleyball_rl.environment import (
    Volleyball3v3Env,
    parallel_env,
    sample_serving_team,
)
from volleyball_rl.geometry import Team
from volleyball_rl.policies import (
    BallChaserPolicy,
    FormationContext,
    RandomPolicy,
    Tactical3v3Policy,
    TeamAction,
    TeamPolicy,
    build_team_observation,
    team_action_to_global,
)
from volleyball_rl.policies.base import (
    global_position_to_team_local,
    legalize_formation,
    team_local_position_to_global,
)


class MatchRenderer(Protocol):
    reset_requested: bool
    quit_requested: bool

    def poll(self) -> bool: ...

    def draw(
        self,
        env: Volleyball3v3Env,
        tactical_targets: dict[Team, tuple[np.ndarray, ...]],
    ) -> None: ...

    def close(self) -> None: ...


def make_policy(name: str, seed: int | None = None) -> TeamPolicy:
    selected = name.lower()
    if selected == "random":
        return RandomPolicy(seed=seed)
    if selected == "chaser":
        return BallChaserPolicy()
    if selected == "tactical":
        return Tactical3v3Policy()
    raise ValueError(f"Unknown policy {name!r}; expected random, chaser, or tactical")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Team):
        return value.value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class TrajectoryLogger:
    """Optional newline-delimited structured logging with bounded overhead."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("w", encoding="utf-8")

    def log_step(
        self,
        rally_id: int,
        env: Volleyball3v3Env,
        actions: dict[str, dict[str, object]],
    ) -> None:
        self._write(
            {
                "record_type": "step",
                "rally_id": rally_id,
                "step": env.cycle,
                "time": env.time,
                "ball": env.ball.snapshot(),
                "possession": env.team_in_possession.value,
                "contact_number": env.contacts_used,
                "players": {
                    player_id: {
                        "position": player.position,
                        "velocity": player.velocity,
                        "movement_action": actions[player_id]["movement"],
                        "ball_action": actions[player_id]["ball_action"],
                        "requested_action_target": actions[player_id]["target"],
                    }
                    for player_id, player in env.players.items()
                },
                "requested_ball_target": env.ball.requested_target,
                "realized_ball_target": env.ball.realized_target,
                "events": env._step_events,
            }
        )

    def log_rally(self, rally_id: int, env: Volleyball3v3Env) -> None:
        contact_counts = Counter(
            str(event["team"]) for event in env.event_log if event["event"] == "contact"
        )
        self._write(
            {
                "record_type": "rally",
                "rally_id": rally_id,
                "winner": None if env.rally_winner is None else env.rally_winner.value,
                "termination_reason": env.termination_reason,
                "contact_counts": dict(contact_counts),
                "duration": env.time,
                "steps": env.cycle,
            }
        )

    def _write(self, record: dict[str, object]) -> None:
        self._stream.write(json.dumps(_jsonable(record), sort_keys=True) + "\n")

    def close(self) -> None:
        self._stream.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def wilson_interval(
    wins: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    proportion = wins / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return (center - margin, center + margin)


def _possession_contact_usage(events: list[dict[str, object]]) -> Counter[int]:
    usage: Counter[int] = Counter()
    current_max = 0
    for event in events:
        if event["event"] == "contact":
            current_max = max(current_max, int(event["contact_number"]))
        elif event["event"] in {"ball_crossed_net", "rally_end"} and current_max:
            usage[current_max] += 1
            current_max = 0
    return usage


@dataclass
class MatchSummary:
    rallies: int = 0
    wins: Counter[str] = field(default_factory=Counter)
    termination_reasons: Counter[str] = field(default_factory=Counter)
    successful_contacts: int = 0
    contact_usage: Counter[int] = field(default_factory=Counter)
    total_steps: int = 0
    total_duration: float = 0.0

    def record(self, env: Volleyball3v3Env) -> None:
        self.rallies += 1
        winner = "draw" if env.rally_winner is None else env.rally_winner.value
        self.wins[winner] += 1
        self.termination_reasons[str(env.termination_reason)] += 1
        self.successful_contacts += sum(
            event["event"] == "contact" for event in env.event_log
        )
        self.contact_usage.update(_possession_contact_usage(env.event_log))
        self.total_steps += env.cycle
        self.total_duration += env.time

    def as_dict(self) -> dict[str, object]:
        win_rates = {
            team: self.wins[team] / self.rallies if self.rallies else 0.0
            for team in ("A", "B", "draw")
        }
        intervals = {
            team: wilson_interval(self.wins[team], self.rallies) for team in ("A", "B")
        }
        return {
            "rallies": self.rallies,
            "wins": dict(self.wins),
            "win_rates": win_rates,
            "win_rate_95ci": intervals,
            "mean_rally_steps": self.total_steps / self.rallies
            if self.rallies
            else 0.0,
            "mean_rally_seconds": self.total_duration / self.rallies
            if self.rallies
            else 0.0,
            "termination_reasons": dict(self.termination_reasons),
            "successful_contacts": self.successful_contacts,
            "mean_successful_contacts": (
                self.successful_contacts / self.rallies if self.rallies else 0.0
            ),
            "contact_usage": {
                str(contact_count): self.contact_usage[contact_count]
                for contact_count in (1, 2, 3)
            },
        }


def _preview_initial_receiving_team(seed: int) -> Team:
    return sample_serving_team(np.random.default_rng(seed))


def reset_with_policy_formations(
    env: Volleyball3v3Env,
    policies: dict[Team, TeamPolicy],
    *,
    seed: int,
    initial_receiving_team: Team | None = None,
    serving_team: Team | None = None,
    reset_position_jitter: float = 0.0,
) -> None:
    """Select two legal formations, then launch the seeded neutral free ball."""

    if initial_receiving_team is not None and serving_team is not None:
        raise ValueError(
            "Specify initial_receiving_team, not both it and legacy serving_team"
        )
    if serving_team is not None:
        initial_receiving_team = Team.B if serving_team is Team.A else Team.A
    receiving_team = (
        _preview_initial_receiving_team(seed)
        if initial_receiving_team is None
        else initial_receiving_team
    )
    preview_options: dict[str, object] = {
        "initial_ball_mode": "center_free_ball",
        "initial_receiving_team": receiving_team.value,
        "reset_position_jitter": 0.0,
    }
    env.reset(seed=seed, options=preview_options)
    initial_ball_target = env.initial_ball_target
    first_team = Team.B if receiving_team is Team.A else Team.A
    first_selection = legalize_formation(
        policies[first_team].select_formation(
            FormationContext(
                team=first_team, serving=False, initial_receiving=False
            )
        ),
        serving=False,
    )
    first_global = tuple(
        team_local_position_to_global(position, first_team)
        for position in first_selection.positions
    )
    seen_by_receiver = tuple(
        global_position_to_team_local(position, receiving_team)
        for position in first_global
    )
    receiving_selection = legalize_formation(
        policies[receiving_team].select_formation(
            FormationContext(
                team=receiving_team,
                serving=False,
                initial_receiving=True,
                opponent_formation=seen_by_receiver,
                opponent_server_index=None,
            )
        ),
        serving=False,
    )
    receiving_global = tuple(
        team_local_position_to_global(position, receiving_team)
        for position in receiving_selection.positions
    )
    formations = {
        first_team.value: np.asarray(first_global, dtype=np.float64),
        receiving_team.value: np.asarray(receiving_global, dtype=np.float64),
    }
    reset_options: dict[str, object] = {
        "initial_ball_mode": "center_free_ball",
        "initial_receiving_team": receiving_team.value,
        "initial_ball_target": initial_ball_target,
        "formations": formations,
        "reset_position_jitter": reset_position_jitter,
    }
    env.reset(
        seed=seed,
        options=reset_options,
    )


def run_policy_match(
    team_a: TeamPolicy,
    team_b: TeamPolicy,
    *,
    rallies: int,
    seed: int,
    logger: TrajectoryLogger | None = None,
    renderer: MatchRenderer | None = None,
    env: Volleyball3v3Env | None = None,
    initial_receiving_schedule: list[Team] | tuple[Team, ...] | None = None,
    serving_schedule: list[Team] | tuple[Team, ...] | None = None,
    reset_position_jitter: float = 0.0,
) -> MatchSummary:
    if rallies <= 0:
        raise ValueError("rallies must be positive")
    if initial_receiving_schedule is not None and serving_schedule is not None:
        raise ValueError(
            "Specify initial_receiving_schedule, not legacy serving_schedule"
        )
    if initial_receiving_schedule is not None and len(initial_receiving_schedule) < rallies:
        raise ValueError(
            "initial_receiving_schedule must contain at least one team per rally"
        )
    if serving_schedule is not None and len(serving_schedule) < rallies:
        raise ValueError("serving_schedule must contain at least one team per rally")
    selected_env = parallel_env() if env is None else env
    policies = {Team.A: team_a, Team.B: team_b}
    summary = MatchSummary()
    stop = False

    for rally_id in range(rallies):
        rally_seed = seed + rally_id
        forced_receiving = (
            None
            if initial_receiving_schedule is None
            else initial_receiving_schedule[rally_id]
        )
        legacy_forced_serving = (
            None if serving_schedule is None else serving_schedule[rally_id]
        )
        reset_with_policy_formations(
            selected_env,
            policies,
            seed=rally_seed,
            initial_receiving_team=forced_receiving,
            serving_team=legacy_forced_serving,
            reset_position_jitter=reset_position_jitter,
        )
        while selected_env.agents:
            if renderer is not None:
                advance = renderer.poll()
                if renderer.quit_requested:
                    stop = True
                    break
                if renderer.reset_requested:
                    reset_with_policy_formations(
                        selected_env,
                        policies,
                        seed=rally_seed,
                        initial_receiving_team=forced_receiving,
                        serving_team=legacy_forced_serving,
                        reset_position_jitter=reset_position_jitter,
                    )
                    renderer.reset_requested = False
                    continue
                if not advance:
                    renderer.draw(selected_env, {})
                    continue

            team_actions: dict[Team, TeamAction] = {}
            actions: dict[str, dict[str, object]] = {}
            for team in (Team.A, Team.B):
                observation = build_team_observation(selected_env, team)
                team_actions[team] = policies[team].act(observation)
                actions.update(team_action_to_global(team_actions[team], team))
            selected_env.step(actions)
            if logger is not None:
                logger.log_step(rally_id, selected_env, actions)
            if renderer is not None:
                renderer.draw(
                    selected_env,
                    {
                        team: team_actions[team].tactical_targets
                        for team in (Team.A, Team.B)
                    },
                )

        if stop:
            break
        summary.record(selected_env)
        if logger is not None:
            logger.log_rally(rally_id, selected_env)

    if renderer is not None:
        renderer.close()
    selected_env.close()
    return summary
