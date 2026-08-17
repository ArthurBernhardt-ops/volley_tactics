from __future__ import annotations

import numpy as np
import pytest

from volleyball_rl import params
from volleyball_rl.ball_actions import (
    DirectionalReachProfile,
    attack_profile_from_params,
    clip_target_to_reachable,
    directional_reach,
    is_target_reachable,
    pass_profile_from_params,
    resolve_target,
)
from volleyball_rl.geometry import Team, local_direction_from_angle
from volleyball_rl.player import Player, PlayerCapabilities


@pytest.fixture(
    params=[pass_profile_from_params, attack_profile_from_params],
    ids=["pass", "attack"],
)
def profile(request: pytest.FixtureRequest) -> DirectionalReachProfile:
    return request.param()


@pytest.mark.parametrize("angle", [0.0, 15.0, 30.0])
def test_forward_sector_has_court_max_reach(
    profile: DirectionalReachProfile, angle: float
) -> None:
    assert directional_reach(angle, profile) == pytest.approx(params.MAX_COURT_REACH)


@pytest.mark.parametrize("angle", [45.0, 60.0])
def test_forward_to_lateral_degradation(
    profile: DirectionalReachProfile, angle: float
) -> None:
    reach = directional_reach(angle, profile)
    assert params.COURT_WIDTH < reach < params.MAX_COURT_REACH


def test_lateral_control_point(profile: DirectionalReachProfile) -> None:
    assert directional_reach(90.0, profile) == pytest.approx(params.COURT_WIDTH)


@pytest.mark.parametrize("angle", [120.0, 150.0])
def test_lateral_to_backward_degradation(
    profile: DirectionalReachProfile, angle: float
) -> None:
    reach = directional_reach(angle, profile)
    assert params.COURT_WIDTH / 3.0 < reach < params.COURT_WIDTH


def test_backward_control_point(profile: DirectionalReachProfile) -> None:
    assert directional_reach(180.0, profile) == pytest.approx(params.COURT_WIDTH / 3.0)


@pytest.mark.parametrize("angle", [60.0, 120.0])
def test_ball_reach_is_left_right_symmetric(
    profile: DirectionalReachProfile, angle: float
) -> None:
    assert directional_reach(angle, profile) == pytest.approx(
        directional_reach(-angle, profile)
    )


@pytest.mark.parametrize("boundary", [30.0, 90.0])
def test_piecewise_boundaries_are_continuous(
    profile: DirectionalReachProfile, boundary: float
) -> None:
    epsilon = 1e-6
    at_boundary = directional_reach(boundary, profile)
    assert directional_reach(boundary - epsilon, profile) == pytest.approx(
        at_boundary, abs=1e-8
    )
    assert directional_reach(boundary + epsilon, profile) == pytest.approx(
        at_boundary, abs=1e-8
    )


def test_custom_profile_changes_geometry_and_supports_linear_interpolation() -> None:
    custom = DirectionalReachProfile(
        forward_full_angle_deg=20.0,
        lateral_reference_angle_deg=80.0,
        backward_angle_deg=180.0,
        forward_reach_mode="court_max",
        lateral_reach_field_widths=0.75,
        backward_reach_field_widths=0.2,
        interpolation="linear",
    )
    expected_at_50 = (params.MAX_COURT_REACH + 0.75 * params.COURT_WIDTH) / 2.0
    assert directional_reach(50.0, custom) == pytest.approx(expected_at_50)
    assert directional_reach(80.0, custom) == pytest.approx(0.75 * params.COURT_WIDTH)
    assert directional_reach(180.0, custom) == pytest.approx(0.2 * params.COURT_WIDTH)
    assert directional_reach(45.0, custom) != pytest.approx(
        directional_reach(45.0, pass_profile_from_params())
    )


def test_field_width_scales_lateral_and_backward_reach() -> None:
    profile = pass_profile_from_params()
    changed_width = 12.0
    assert directional_reach(90.0, profile, court_width=changed_width) == pytest.approx(
        profile.lateral_reach_field_widths * changed_width
    )
    assert directional_reach(
        180.0, profile, court_width=changed_width
    ) == pytest.approx(profile.backward_reach_field_widths * changed_width)


def test_smoothstep_and_linear_are_separate_strategies() -> None:
    smooth = pass_profile_from_params()
    linear = DirectionalReachProfile(
        smooth.forward_full_angle_deg,
        smooth.lateral_reference_angle_deg,
        smooth.backward_angle_deg,
        smooth.forward_reach_mode,
        smooth.lateral_reach_field_widths,
        smooth.backward_reach_field_widths,
        "linear",
    )
    assert directional_reach(45.0, smooth) != pytest.approx(
        directional_reach(45.0, linear)
    )


def test_pass_and_attack_profiles_can_be_overridden_independently() -> None:
    shorter_pass = DirectionalReachProfile(
        15.0, 75.0, 180.0, "court_max", 0.5, 0.1, "linear"
    )
    capabilities = PlayerCapabilities(pass_profile=shorter_pass)
    assert capabilities.pass_profile is shorter_pass
    assert capabilities.attack_profile == attack_profile_from_params()


@pytest.mark.parametrize("action_type", ["pass", "attack"])
def test_reach_check_and_clipping_preserve_direction(action_type: str) -> None:
    player = Player("a", Team.A, np.array([4.5, 8.0]))
    requested = (
        player.position
        + player.local_to_global(local_direction_from_angle(180.0)) * 10.0
    )
    assert not is_target_reachable(player, requested, action_type)  # type: ignore[arg-type]
    clipped = clip_target_to_reachable(player, requested, action_type)  # type: ignore[arg-type]
    original_vector = requested - player.position
    clipped_vector = clipped - player.position
    assert np.linalg.norm(clipped_vector) == pytest.approx(params.COURT_WIDTH / 3.0)
    assert clipped_vector / np.linalg.norm(clipped_vector) == pytest.approx(
        original_vector / np.linalg.norm(original_vector)
    )


def test_court_boundary_is_final_constraint() -> None:
    player = Player("a", Team.A, np.array([4.5, 8.0]))
    requested = np.array([4.5, 40.0])
    clipped = clip_target_to_reachable(player, requested, "pass")
    assert clipped == pytest.approx([4.5, params.COURT_LENGTH])


def test_zero_distance_target_is_reachable() -> None:
    player = Player("a", Team.A, np.array([4.5, 4.5]))
    assert is_target_reachable(player, player.position, "pass")
    assert clip_target_to_reachable(player, player.position, "attack") == pytest.approx(
        player.position
    )


def test_overreach_behavior_can_clip_or_reject() -> None:
    player = Player("a", Team.A, np.array([4.5, 8.0]))
    requested = np.array([4.5, -5.0])
    clipped = resolve_target(player, requested, "pass", "clip")
    rejected = resolve_target(player, requested, "pass", "reject")
    assert clipped.clipped and clipped.resolved_target is not None
    assert not rejected.reachable and rejected.resolved_target is None
