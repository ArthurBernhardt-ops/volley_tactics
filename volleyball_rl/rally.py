"""Explicit rally-state data independent of PettingZoo integration."""

from __future__ import annotations

from dataclasses import dataclass

from volleyball_rl.geometry import Team


def opponent(team: Team) -> Team:
    """Return the opposite court team."""
    return Team.B if team is Team.A else Team.A


@dataclass
class RallyState:
    serving_team: Team
    team_in_possession: Team
    contacts_used: int = 0
    last_touch_player: str | None = None
    rally_active: bool = True
    rally_winner: Team | None = None
    termination_reason: str | None = None

    def snapshot(self) -> dict[str, object]:
        return {
            "serving_team": self.serving_team.value,
            "team_in_possession": self.team_in_possession.value,
            "contacts_used": self.contacts_used,
            "last_touch_player": self.last_touch_player,
            "rally_active": self.rally_active,
            "rally_winner": (
                None if self.rally_winner is None else self.rally_winner.value
            ),
            "termination_reason": self.termination_reason,
        }
