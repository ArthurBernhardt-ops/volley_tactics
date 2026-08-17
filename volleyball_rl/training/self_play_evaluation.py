"""Recurrent-safe self-play evaluation and trajectory collection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from volleyball_rl.geometry import Team
from volleyball_rl.paired_match import PairedTeamMatch


class ModelRunner:
    """One policy instance with episode-local recurrent state."""

    def __init__(self, model: Any, *, deterministic: bool) -> None:
        self.model = model
        self.deterministic = deterministic
        self.state: tuple[np.ndarray, ...] | None = None
        self.episode_start = np.ones(1, dtype=bool)

    def reset(self) -> None:
        self.state = None
        self.episode_start[...] = True

    def act(self, observation: np.ndarray) -> np.ndarray:
        action, self.state = self.model.predict(
            observation,
            state=self.state,
            episode_start=self.episode_start,
            deterministic=self.deterministic,
        )
        self.episode_start[...] = False
        return np.asarray(action, dtype=np.float32)


@dataclass(frozen=True)
class EvaluationEpisode:
    learner_won: bool
    opponent_won: bool
    draw: bool
    duration: float
    termination_reason: str
    successful_contacts: int
    successful_passes: int
    successful_attacks: int
    trajectory: list[dict[str, Any]]


def run_evaluation_episode(
    learner_model: Any,
    opponent_model: Any,
    *,
    seed: int,
    learner_team: Team,
    initial_receiving_team: Team,
    deterministic: bool,
    reset_position_jitter: float,
) -> EvaluationEpisode:
    match = PairedTeamMatch(reset_position_jitter=reset_position_jitter)
    learner = ModelRunner(learner_model, deterministic=deterministic)
    frozen_opponent = ModelRunner(opponent_model, deterministic=deterministic)
    runners = {"ppo_a": learner, "ppo_b": frozen_opponent}
    mapping = {
        "ppo_a": learner_team,
        "ppo_b": Team.B if learner_team is Team.A else Team.A,
    }
    try:
        observations = match.reset(
            seed=seed,
            initial_receiving_team=initial_receiving_team,
            identity_to_team=mapping,
        )
        learner.reset()
        frozen_opponent.reset()
        while match.current_setup_actor is not None:
            actor = match.current_setup_actor
            observations = match.apply_setup_action(
                actor, runners[actor].act(observations[actor])
            )
        trajectory = [match.trajectory_sample()]
        while not match.done:
            result = match.step_interval(
                {
                    identity: runners[identity].act(observations[identity])
                    for identity in ("ppo_a", "ppo_b")
                }
            )
            observations = result.observations
            trajectory.extend(match.last_interval_ball_trace)
        contacts = [
            event
            for event in match.simulator.event_log
            if event.get("event") == "contact"
            and event.get("team") == learner_team.value
        ]
        winner = match.simulator.rally_winner
        return EvaluationEpisode(
            learner_won=winner is learner_team,
            opponent_won=winner is not None and winner is not learner_team,
            draw=winner is None,
            duration=float(match.simulator.time),
            termination_reason=str(match.simulator.termination_reason),
            successful_contacts=len(contacts),
            successful_passes=sum(
                event.get("action_type") == "controlled_pass" for event in contacts
            ),
            successful_attacks=sum(
                event.get("action_type") == "attack" for event in contacts
            ),
            trajectory=trajectory,
        )
    finally:
        match.close()


def evaluate_self_play_models(
    learner_model: Any,
    opponent_model: Any,
    *,
    rallies: int,
    seed: int,
    deterministic: bool = True,
    reset_position_jitter: float = 0.0,
) -> dict[str, Any]:
    if rallies <= 0 or rallies % 4 != 0:
        raise ValueError("rallies must be positive and divisible by four")
    wins = losses = draws = contacts = passes = attacks = 0
    durations: list[float] = []
    reasons: Counter[str] = Counter()
    splits: dict[str, dict[str, int]] = {}
    for index in range(rallies):
        learner_team = Team.A if (index // 2) % 2 == 0 else Team.B
        receiving_team = Team.A if index % 2 == 0 else Team.B
        episode = run_evaluation_episode(
            learner_model,
            opponent_model,
            seed=seed + index,
            learner_team=learner_team,
            initial_receiving_team=receiving_team,
            deterministic=deterministic,
            reset_position_jitter=reset_position_jitter,
        )
        wins += int(episode.learner_won)
        losses += int(episode.opponent_won)
        draws += int(episode.draw)
        contacts += episode.successful_contacts
        passes += episode.successful_passes
        attacks += episode.successful_attacks
        durations.append(episode.duration)
        reasons[episode.termination_reason] += 1
        split_name = (
            f"side_{learner_team.value}|"
            f"initially_receiving_{int(learner_team is receiving_team)}"
        )
        split = splits.setdefault(split_name, {"games": 0, "wins": 0})
        split["games"] += 1
        split["wins"] += int(episode.learner_won)
    return {
        "rallies": rallies,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / rallies,
        "points_scored": wins,
        "points_conceded": losses,
        "timeout_rate": draws / rallies,
        "mean_rally_seconds": float(np.mean(durations)),
        "successful_contacts": contacts,
        "successful_passes": passes,
        "successful_attacks": attacks,
        "termination_reasons": dict(reasons),
        "side_receive_splits": {
            key: {
                **value,
                "win_rate": value["wins"] / value["games"],
            }
            for key, value in splits.items()
        },
    }
