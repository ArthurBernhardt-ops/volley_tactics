"""Batch game analysis without visualization or trajectory recording."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path

from volleyball_rl.geometry import Team

from . import params
from .coverage import CoverageTracker
from .models import ReachProfile
from .run_output import output_root
from .simulation import VolleyballCinema


CONTACT_EVENT_ROLES = {
    "receive": "receiver",
    "setter_contact": "setter",
    "attacker_contact": "attacker",
}


def _contact_metrics(
    events: list[dict[str, object]],
    group_field: str,
    *,
    required_groups: tuple[str, ...] = (),
) -> dict[str, object]:
    raw: dict[str, dict[str, Counter[str]]] = {
        group: {role: Counter() for role in CONTACT_EVENT_ROLES.values()}
        for group in required_groups
    }
    for event in events:
        role = CONTACT_EVENT_ROLES.get(str(event["event"]))
        if role is None:
            continue
        group = str(event[group_field])
        roles = raw.setdefault(
            group, {name: Counter() for name in CONTACT_EVENT_ROLES.values()}
        )
        roles[role]["attempts"] += 1
        if not bool(event["success"]):
            roles[role]["failures"] += 1

    result: dict[str, object] = {}
    for group, roles in sorted(raw.items()):
        attempts = sum(counts["attempts"] for counts in roles.values())
        failures = sum(counts["failures"] for counts in roles.values())
        by_role = {}
        for role, counts in roles.items():
            role_attempts = counts["attempts"]
            role_failures = counts["failures"]
            by_role[role] = {
                "attempts": role_attempts,
                "failures": role_failures,
                "failure_rate": (
                    role_failures / role_attempts if role_attempts else None
                ),
            }
        result[group] = {
            "attempts": attempts,
            "failures": failures,
            "failure_rate": failures / attempts if attempts else None,
            "by_role": by_role,
        }
    return result


def _team_correlation(openings: list[Team], winners: list[Team]) -> float | None:
    """Return the phi/Pearson correlation for Team A=1 and Team B=0."""
    opening_values = [1.0 if team is Team.A else 0.0 for team in openings]
    winner_values = [1.0 if team is Team.A else 0.0 for team in winners]
    opening_mean = sum(opening_values) / len(opening_values)
    winner_mean = sum(winner_values) / len(winner_values)
    numerator = sum(
        (opening - opening_mean) * (winner - winner_mean)
        for opening, winner in zip(opening_values, winner_values, strict=True)
    )
    opening_variance = sum((opening - opening_mean) ** 2 for opening in opening_values)
    winner_variance = sum((winner - winner_mean) ** 2 for winner in winner_values)
    denominator = math.sqrt(opening_variance * winner_variance)
    return None if denominator == 0.0 else numerator / denominator


def _pearson_correlation(first: list[float], second: list[float]) -> float | None:
    if len(first) != len(second) or not first:
        raise ValueError("Correlation inputs must be non-empty and equally sized")
    first_mean = sum(first) / len(first)
    second_mean = sum(second) / len(second)
    numerator = sum(
        (left - first_mean) * (right - second_mean)
        for left, right in zip(first, second, strict=True)
    )
    denominator = math.sqrt(
        sum((value - first_mean) ** 2 for value in first)
        * sum((value - second_mean) ** 2 for value in second)
    )
    return None if denominator == 0.0 else numerator / denominator


def analyze_games(
    first_seed: int,
    *,
    game_count: int = params.ANALYSIS_GAME_COUNT,
    target_score: int = params.GAME_TARGET_SCORE,
    smart_defence: bool = False,
) -> dict[str, object]:
    """Run seeded games and return aggregate and per-game contact statistics."""
    if game_count <= 0:
        raise ValueError("game_count must be positive")
    if target_score <= 0:
        raise ValueError("target_score must be positive")

    games: list[dict[str, object]] = []
    openings: list[Team] = []
    winners: list[Team] = []
    opening_counts: Counter[Team] = Counter()
    winner_counts: Counter[Team] = Counter()
    failed_contacts: Counter[str] = Counter()
    point_reasons: Counter[str] = Counter()
    scorelines: Counter[str] = Counter()
    all_contact_events: list[dict[str, object]] = []
    aggregate_coverage = CoverageTracker()
    coverage_advantages: list[float] = []
    winner_signs: list[float] = []
    better_coverage_wins = 0
    better_coverage_losses = 0
    coverage_ties = 0

    for seed in range(first_seed, first_seed + game_count):
        simulation = VolleyballCinema(
            seed=seed,
            record_trajectories=False,
            smart_defence=smart_defence,
        )
        opening = simulation.rally.opening_receiving_team
        winner = simulation.run_game(target_score=target_score)
        reasons = Counter(
            str(event["reason"])
            for event in simulation.rally.event_log
            if event["event"] == "point"
        )
        contact_events = [
            event
            for event in simulation.rally.event_log
            if event["event"] in CONTACT_EVENT_ROLES
        ]
        all_contact_events.extend(contact_events)
        contacts = {
            "receiver": reasons["missed_receive"],
            "setter": reasons["missed_set"],
            "attacker": reasons["missed_attack"],
        }
        score_a = simulation.rally.score[Team.A]
        score_b = simulation.rally.score[Team.B]
        coverage = simulation.coverage.report_all()
        area_a = float(coverage[Team.A.value]["average_covered_area_m2"])
        area_b = float(coverage[Team.B.value]["average_covered_area_m2"])
        advantage = area_a - area_b
        aggregate_coverage.merge(simulation.coverage)
        coverage_advantages.append(advantage)
        winner_signs.append(1.0 if winner is Team.A else -1.0)
        if math.isclose(advantage, 0.0, abs_tol=1.0e-12):
            coverage_ties += 1
            better_coverage_team_won: bool | None = None
        else:
            better_team = Team.A if advantage > 0.0 else Team.B
            better_coverage_team_won = better_team is winner
            if better_coverage_team_won:
                better_coverage_wins += 1
            else:
                better_coverage_losses += 1
        openings.append(opening)
        winners.append(winner)
        opening_counts[opening] += 1
        winner_counts[winner] += 1
        failed_contacts.update(contacts)
        point_reasons.update(reasons)
        scorelines[f"{score_a}-{score_b}"] += 1
        games.append(
            {
                "seed": seed,
                "opening_receiving_team": opening.value,
                "winner": winner.value,
                "score": {Team.A.value: score_a, Team.B.value: score_b},
                "opening_team_won": opening is winner,
                "area_coverage": coverage,
                "coverage_advantage_a_minus_b_m2": advantage,
                "better_coverage_team_won": better_coverage_team_won,
                "failed_contacts": contacts,
                "contact_metrics_by_reach_profile": _contact_metrics(
                    contact_events,
                    "reach_profile",
                    required_groups=tuple(profile.value for profile in ReachProfile),
                ),
                "attack_out_points": reasons["attack_out"],
                "simulated_seconds": round(simulation.time, 9),
            }
        )

    opening_wins = sum(opening is winner for opening, winner in zip(openings, winners))
    return {
        "game_count": game_count,
        "target_score": target_score,
        "seed_start": first_seed,
        "seed_end": first_seed + game_count - 1,
        "opening_courts": {
            Team.A.value: opening_counts[Team.A],
            Team.B.value: opening_counts[Team.B],
        },
        "winners": {
            Team.A.value: winner_counts[Team.A],
            Team.B.value: winner_counts[Team.B],
        },
        "opening_team_wins": opening_wins,
        "opening_team_losses": game_count - opening_wins,
        "opening_team_win_rate": opening_wins / game_count,
        "opening_winner_correlation": _team_correlation(openings, winners),
        "area_coverage": {
            "by_team": aggregate_coverage.report_all(),
            "higher_coverage_team_wins": better_coverage_wins,
            "higher_coverage_team_losses": better_coverage_losses,
            "coverage_ties": coverage_ties,
            "higher_coverage_team_win_rate": (
                better_coverage_wins / (better_coverage_wins + better_coverage_losses)
                if better_coverage_wins + better_coverage_losses
                else None
            ),
            "coverage_advantage_winner_correlation": _pearson_correlation(
                coverage_advantages, winner_signs
            ),
        },
        "failed_contacts": {
            "receiver": failed_contacts["receiver"],
            "setter": failed_contacts["setter"],
            "attacker": failed_contacts["attacker"],
        },
        "contact_metrics_by_reach_profile": _contact_metrics(
            all_contact_events,
            "reach_profile",
            required_groups=tuple(profile.value for profile in ReachProfile),
        ),
        "contact_metrics_by_player": _contact_metrics(all_contact_events, "player"),
        "attack_out_points": point_reasons["attack_out"],
        "point_reasons": dict(sorted(point_reasons.items())),
        "scorelines": dict(sorted(scorelines.items())),
        "games": games,
    }


def save_analysis(report: dict[str, object], *, root: Path | None = None) -> Path:
    """Save one collision-safe JSON report under ``volley_cinema/outputs``."""
    selected_root = output_root() if root is None else Path(root)
    selected_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime(params.RUN_DIRECTORY_TIMESTAMP_FORMAT)
    seed_start = report["seed_start"]
    seed_end = report["seed_end"]
    base_name = f"analysis_{timestamp}_seeds_{seed_start}_{seed_end}"
    path = selected_root / f"{base_name}.json"
    suffix = 1
    while path.exists():
        path = selected_root / f"{base_name}_{suffix:03d}.json"
        suffix += 1
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
