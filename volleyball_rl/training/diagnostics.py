"""Pair-level robustness scoring, asymmetry metrics, and exploit diagnostics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def paired_asymmetries(paired: dict[str, Any]) -> tuple[float, float]:
    """Return maximum physical-side and initial-receiving score asymmetry."""

    grouped: dict[str, dict[str, list[tuple[int, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    splits = paired.get(
        "physical_side_and_initial_receive_splits",
        paired.get("physical_side_and_serve_splits", {}),
    )
    for key, result in splits.items():
        identity, side_part, receiving_part = key.split("|")
        receiving_part = receiving_part.replace("serving_", "initially_receiving_")
        rallies = int(result["rallies"])
        rate = float(result["score_rate"])
        grouped[identity][side_part].append((rallies, rate))
        grouped[identity][receiving_part].append((rallies, rate))

    def weighted(entries: list[tuple[int, float]]) -> float:
        total = sum(count for count, _ in entries)
        return sum(count * rate for count, rate in entries) / total if total else 0.0

    side_differences = []
    receive_differences = []
    for identity in ("ppo_a", "ppo_b"):
        values = grouped[identity]
        side_differences.append(
            abs(weighted(values["side_A"]) - weighted(values["side_B"]))
        )
        receive_differences.append(
            abs(
                weighted(values["initially_receiving_0"])
                - weighted(values["initially_receiving_1"])
            )
        )
    return max(side_differences), max(receive_differences)


def _historical_score_rates(reference_results: dict[str, Any]) -> list[float]:
    return [
        float(result["current_score_rate"])
        for reference in reference_results.values()
        for result in reference.values()
    ]


def robustness_components(
    paired: dict[str, Any],
    scripted: dict[str, Any],
    reference_results: dict[str, Any],
) -> dict[str, float]:
    side_asymmetry, receive_asymmetry = paired_asymmetries(paired)
    scripted_mean = float(
        np.mean([float(result["ppo_score_rate"]) for result in scripted.values()])
    )
    historical_rates = _historical_score_rates(reference_results)
    historical_mean = float(np.mean(historical_rates)) if historical_rates else 0.5
    return {
        "paired_balance": 1.0
        - abs(float(paired["ppo_a_score_rate"]) - float(paired["ppo_b_score_rate"])),
        "scripted_mean_score_rate": scripted_mean,
        "earlier_pair_mean_score_rate": historical_mean,
        "non_timeout_rate": 1.0 - float(paired["timeout_rate"]),
        "side_symmetry": 1.0 - side_asymmetry,
        "initial_receive_symmetry": 1.0 - receive_asymmetry,
        "side_asymmetry": side_asymmetry,
        "initial_receive_asymmetry": receive_asymmetry,
    }


def robust_pair_score(components: dict[str, float]) -> float:
    """Aggregate pair metric; no reward or training behavior depends on it."""

    return float(
        0.25 * components["paired_balance"]
        + 0.25 * components["scripted_mean_score_rate"]
        + 0.20 * components["earlier_pair_mean_score_rate"]
        + 0.10 * components["non_timeout_rate"]
        + 0.10 * components["side_symmetry"]
        + 0.10 * components["initial_receive_symmetry"]
    )


def detect_exploits(
    paired: dict[str, Any], reference_results: dict[str, Any]
) -> list[dict[str, Any]]:
    """Flag observable degeneracies without altering rewards or opponents."""

    flags: list[dict[str, Any]] = []
    rallies = int(paired["rallies"])
    reasons = paired["termination_reasons"]
    diagnostics = paired.get("diagnostic_counts", {})
    _, receive_asymmetry = paired_asymmetries(paired)
    mean_contacts = sum(
        float(value) for value in paired.get("mean_successful_contacts", {}).values()
    )

    def add(name: str, evidence: dict[str, Any], classification: str) -> None:
        flags.append(
            {
                "name": name,
                "evidence": evidence,
                "classification": classification,
                "reward_changed": False,
            }
        )

    if receive_asymmetry >= 0.80 and mean_contacts <= 0.10:
        add(
            "degenerate_initial_ball_loop",
            {
                "initial_receive_score_asymmetry": receive_asymmetry,
                "mean_successful_contacts_both_teams": mean_contacts,
            },
            "policy_degeneracy",
        )
    if (
        float(diagnostics.get("clustered_formation_rate", 0.0)) >= 0.50
        or float(diagnostics.get("setup_boundary_value_rate", 0.0)) >= 0.95
    ):
        add(
            "degenerate_formation_setup",
            {
                "clustered_formation_rate": diagnostics.get(
                    "clustered_formation_rate", 0.0
                ),
                "setup_boundary_value_rate": diagnostics.get(
                    "setup_boundary_value_rate", 0.0
                ),
            },
            "policy_degeneracy_or_setup_review",
        )
    if float(diagnostics.get("target_clipping_rate", 0.0)) >= 0.90 and int(
        diagnostics.get("target_events", 0)
    ):
        add(
            "clipping_exploit",
            {"target_clipping_rate": diagnostics["target_clipping_rate"]},
            "policy_degeneracy_or_geometry_review",
        )
    if float(paired["timeout_rate"]) >= 0.50:
        add(
            "timeout_stalling",
            {"timeout_rate": paired["timeout_rate"]},
            "policy_degeneracy_or_termination_review",
        )
    historical = _historical_score_rates(reference_results)
    paired_min = min(
        float(paired["ppo_a_score_rate"]), float(paired["ppo_b_score_rate"])
    )
    if historical and paired_min >= 0.25 and float(np.mean(historical)) < 0.20:
        add(
            "cross_generation_coadaptation",
            {
                "current_pair_min_score_rate": paired_min,
                "earlier_pair_mean_score_rate": float(np.mean(historical)),
            },
            "policy_coadaptation",
        )
    if reasons:
        dominant_reason, count = max(reasons.items(), key=lambda item: item[1])
        dominant_rate = int(count) / rallies
        if dominant_rate >= 0.90:
            add(
                "repetitive_rule_outcome",
                {"reason": dominant_reason, "rate": dominant_rate},
                "policy_degeneracy_or_rule_bug_review",
            )
    return flags


def matrix_rows(evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten current, scripted, and earlier-pair evaluations for CSV matrices."""

    paired_round = int(evaluation["paired_round"])
    paired = evaluation["paired"]
    rows = [
        {
            "paired_round": paired_round,
            "focal_policy": "ppo_a",
            "opponent": "current_ppo_b",
            "score_rate": paired["ppo_a_score_rate"],
            "timeout_rate": paired["timeout_rate"],
        },
        {
            "paired_round": paired_round,
            "focal_policy": "ppo_b",
            "opponent": "current_ppo_a",
            "score_rate": paired["ppo_b_score_rate"],
            "timeout_rate": paired["timeout_rate"],
        },
    ]
    for key, result in evaluation["scripted"].items():
        focal, baseline = key.split("_vs_")
        rows.append(
            {
                "paired_round": paired_round,
                "focal_policy": focal,
                "opponent": baseline,
                "score_rate": result["ppo_score_rate"],
                "timeout_rate": result["timeout_rate"],
            }
        )
    for reference_name, comparisons in evaluation[
        "earlier_checkpoint_evaluation"
    ].items():
        for comparison_name, result in comparisons.items():
            focal, opponent = comparison_name.split("_vs_")
            rows.append(
                {
                    "paired_round": paired_round,
                    "focal_policy": focal,
                    "opponent": f"{reference_name}_{opponent}",
                    "score_rate": result["current_score_rate"],
                    "timeout_rate": result["timeout_rate"],
                }
            )
    return rows
