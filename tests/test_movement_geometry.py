from __future__ import annotations

import math

import numpy as np
import pytest

from volleyball_rl import params
from volleyball_rl.geometry import (
    Team,
    absolute_directional_angle,
    global_to_local,
    local_direction_from_angle,
    local_to_global,
    normalize_direction,
    signed_angle,
    signed_directional_angle,
)
from volleyball_rl.player import (
    Player,
    PlayerCapabilities,
    directional_velocity_limit,
    movement_velocity,
)


def expected_ellipse_speed(angle_deg: float, capabilities: PlayerCapabilities) -> float:
    direction = local_direction_from_angle(angle_deg)
    longitudinal = (
        capabilities.forward_speed
        if direction[1] >= 0.0
        else capabilities.backward_speed
    )
    return 1.0 / math.sqrt(
        (direction[0] / capabilities.lateral_speed) ** 2
        + (direction[1] / longitudinal) ** 2
    )


@pytest.mark.parametrize("team", [Team.A, Team.B])
def test_global_local_round_trip(team: Team) -> None:
    local = np.array([1.25, -2.5])
    assert np.allclose(global_to_local(local_to_global(local, team), team), local)


def test_team_facing_and_local_right_directions() -> None:
    assert np.allclose(local_to_global([0.0, 1.0], Team.A), [0.0, 1.0])
    assert np.allclose(local_to_global([0.0, 1.0], Team.B), [0.0, -1.0])
    assert np.allclose(local_to_global([1.0, 0.0], Team.A), [1.0, 0.0])
    assert np.allclose(local_to_global([1.0, 0.0], Team.B), [-1.0, 0.0])


def test_direction_helpers() -> None:
    assert signed_directional_angle([0.0, 1.0]) == pytest.approx(0.0)
    assert signed_directional_angle([1.0, 0.0]) == pytest.approx(90.0)
    assert signed_directional_angle([-1.0, 0.0]) == pytest.approx(-90.0)
    assert absolute_directional_angle(
        local_direction_from_angle(-135.0)
    ) == pytest.approx(135.0)
    assert signed_angle([0.0, 1.0], local_direction_from_angle(45.0)) == pytest.approx(
        45.0
    )
    assert np.allclose(normalize_direction([3.0, 4.0]), [0.6, 0.8])
    assert np.allclose(normalize_direction([0.0, 0.0]), [0.0, 0.0])


def test_default_cardinal_movement_speeds() -> None:
    capabilities = PlayerCapabilities()
    assert directional_velocity_limit([0.0, 1.0], capabilities) == pytest.approx(4.0)
    assert directional_velocity_limit([1.0, 0.0], capabilities) == pytest.approx(2.8)
    assert directional_velocity_limit([-1.0, 0.0], capabilities) == pytest.approx(2.8)
    assert directional_velocity_limit([0.0, -1.0], capabilities) == pytest.approx(2.0)
    assert capabilities.forward_speed == pytest.approx(
        2.0 * capabilities.backward_speed
    )


@pytest.mark.parametrize("angle", [30.0, 45.0, 60.0, 120.0, 135.0])
def test_intermediate_speed_matches_asymmetric_ellipse(angle: float) -> None:
    capabilities = PlayerCapabilities()
    actual = directional_velocity_limit(local_direction_from_angle(angle), capabilities)
    assert actual == pytest.approx(expected_ellipse_speed(angle, capabilities))


@pytest.mark.parametrize("angle", [30.0, 45.0, 60.0, 120.0, 135.0])
def test_left_right_speed_symmetry(angle: float) -> None:
    positive = directional_velocity_limit(local_direction_from_angle(angle))
    negative = directional_velocity_limit(local_direction_from_angle(-angle))
    assert positive == pytest.approx(negative)


def test_requested_magnitude_is_preserved_or_clamped() -> None:
    half_request = movement_velocity([0.0, 0.5])
    oversized_request = movement_velocity([0.0, 3.0])
    assert np.linalg.norm(half_request) == pytest.approx(
        params.PLAYER_FORWARD_SPEED / 2.0
    )
    assert np.linalg.norm(oversized_request) == pytest.approx(
        params.PLAYER_FORWARD_SPEED
    )


def test_team_a_and_b_have_equivalent_local_movement() -> None:
    local_request = local_direction_from_angle(45.0)
    player_a = Player("a", Team.A, np.array([2.0, 3.0]))
    player_b = Player("b", Team.B, np.array([7.0, 15.0]))
    velocity_a = player_a.apply_movement(local_request)
    velocity_b = player_b.apply_movement(local_request)
    assert np.allclose(
        player_a.global_to_local(velocity_a), player_b.global_to_local(velocity_b)
    )
    assert np.allclose(velocity_a, -velocity_b)


def test_players_cannot_cross_court_or_net_boundaries() -> None:
    player_a = Player("a", Team.A, np.array([params.COURT_WIDTH, params.NET_Y]))
    player_b = Player("b", Team.B, np.array([0.0, params.NET_Y]))
    player_a.apply_movement([1.0, 1.0])
    player_b.apply_movement([1.0, 1.0])
    assert 0.0 <= player_a.position[0] <= params.COURT_WIDTH
    assert 0.0 <= player_a.position[1] <= params.NET_Y
    assert 0.0 <= player_b.position[0] <= params.COURT_WIDTH
    assert params.NET_Y <= player_b.position[1] <= params.COURT_LENGTH
