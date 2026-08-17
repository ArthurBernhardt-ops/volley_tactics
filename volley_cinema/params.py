"""Single editable parameter sheet for :mod:`volley_cinema`.

Coordinates are global ``(x, y)`` metres.  ``x`` runs left-to-right across the
court and ``y`` runs along its length.  Team A owns ``0 <= y <= 9`` and attacks
toward increasing ``y``; Team B owns ``9 <= y <= 18`` and attacks toward
decreasing ``y``.  The net is the line ``y = 9``.
"""

from __future__ import annotations

from pathlib import Path

# ============================================================
# COURT / GRID
# ============================================================

# Full playable court width [m].
COURT_WIDTH = 9.0
# Full playable court length [m].
COURT_LENGTH = 18.0
# Longitudinal coordinate of the net [m].
NET_Y = COURT_LENGTH / 2.0
# Playable depth of one team half [m].
HALF_COURT_LENGTH = COURT_LENGTH / 2.0
# Volleyball net height used to guarantee visible clearance [m].
NET_HEIGHT = 2.43
# Minimum vertical clearance above the net during an attack [m].
NET_CLEARANCE = 0.12
# Cells along each axis of an opponent half; 9 creates 81 targets.
ATTACK_GRID_SIZE = 9
# Chebyshev exclusion radius around occupied grid cells [cells].
ATTACK_EXCLUSION_RADIUS_CELLS = 1


# ============================================================
# DEFAULT TACTICAL POSITIONS
# ============================================================

# Team A formation in global (x, y) coordinates [m].
TEAM_A_DEFAULT_POSITIONS = [
    (2.0, 3.0),
    (4.5, 7.2),
    (7.0, 3.0),
]

# Team B formation in global (x, y) coordinates [m].
TEAM_B_DEFAULT_POSITIONS = [
    (7.0, 15.0),
    (4.5, 10.8),
    (2.0, 15.0),
]


# ============================================================
# PLAYER MOVEMENT
# ============================================================

# Maximum forward movement speed [m/s].
PLAYER_FORWARD_SPEED = 4.0
# Lateral/shuffle speed as a fraction of forward speed [-].
PLAYER_LATERAL_SPEED_RATIO = 0.80
# Backward movement speed as a fraction of forward speed [-].
PLAYER_BACKWARD_SPEED_RATIO = 0.60
# Maximum change in player velocity [m/s²].
PLAYER_ACCELERATION = 6.0
# Distance at which a player is considered to have reached
# its tactical target [m].
TARGET_POSITION_TOLERANCE = 0.10
# Keep player center away from court boundaries [m].
PLAYER_BOUNDARY_MARGIN = 0.20
# Minimum desired distance between player centers [m].
MIN_PLAYER_SEPARATION = 0.65
# Maximum distance of a smart-defence target from its configured home [m].
SMART_DEFENCE_HOME_RADIUS = 4.0
# Candidate spacing used by the smart-defence formation search [m].
SMART_DEFENCE_GRID_STEP = 0.50
# Spatial resolution of the smart-defence coverage objective [m].
SMART_DEFENCE_COVERAGE_STEP = 0.50
# Movement horizon represented by the smart-defence coverage objective [s].
SMART_DEFENCE_COVERAGE_HORIZON = 1.0
# Extra weight assigned near the current ball's projected threat position [-].
SMART_DEFENCE_BALL_WEIGHT = 2.0
# Gaussian length scale of the ball-threat weighting [m].
SMART_DEFENCE_BALL_SIGMA = 2.0


# ============================================================
# OFFENSIVE PREPARATION
# ============================================================

# Setter preparation distance from the net [m].
SETTER_DISTANCE_FROM_NET = 1.15
# Attacker preparation distance from the net [m].
ATTACK_PREP_DISTANCE_FROM_NET = 0.85
# Optional setter offset along global x [m].
SETTER_HORIZONTAL_OFFSET = 0.0
# Optional attacker offset along global x [m].
ATTACKER_HORIZONTAL_OFFSET = 0.0


# ============================================================
# ATTACK
# ============================================================

# Uniform x/y jitter around a selected cell centre [m]; zero is exact.
ATTACK_TARGET_JITTER = 0.49
# Nominal extra parabolic height of an attack above its linear path [m].
ATTACK_ARC_HEIGHT = 0.75


# ============================================================
# CONTACT / REACH
# ============================================================

# Comfortable contact: ball is well within the player's
# forearm-platform reach [m].
CONTACT_DISTANCE_GOOD = 0.35
# Maximum effective horizontal reach. Beyond this the ball
# cannot realistically be controlled [m].
CONTACT_DISTANCE_FAIL = 0.90
# Even a well-positioned player can mishandle a ball.
CONTACT_MIN_FAIL_PROBABILITY = 0.00
# Impossible beyond maximum reach.
CONTACT_MAX_FAIL_PROBABILITY = 1.00

# Short-reach player's comfortable and maximum contact radii [m].
SMALL_REACH_DISTANCE_GOOD = 0.30
SMALL_REACH_DISTANCE_FAIL = 0.80
# Long-reach player's comfortable and maximum contact radii [m].
LONG_REACH_DISTANCE_GOOD = 0.40
LONG_REACH_DISTANCE_FAIL = 1.00
# Default rosters; the interactive interface can override individual profiles.
TEAM_A_REACH_PROFILES = ("normal", "normal", "normal")
TEAM_B_REACH_PROFILES = ("normal", "normal", "normal")


# ============================================================
# PASS / SET
# ============================================================

# Extra parabolic height of the controlled pass [m].
PASS_ARC_HEIGHT = 0.75
# Extra parabolic height of the set [m].
SET_ARC_HEIGHT = 1.25
# Ball contact height for a receive [m].
RECEIVE_CONTACT_HEIGHT = 0.75
# Ball contact height for a set [m].
SET_CONTACT_HEIGHT = 2.05
# Ball contact height for an attack [m].
ATTACK_CONTACT_HEIGHT = 2.55
# Incoming attack → receiver [s].
ATTACK_FLIGHT_DURATION = 1.10
# Receiver → setter [s].
PASS_FLIGHT_DURATION = 1.70
# Setter → attacker [s].
SET_FLIGHT_DURATION = 2.10
# Initial slow ball that starts a rally [s].
START_BALL_FLIGHT_DURATION = 2.0


# ============================================================
# BALL
# ============================================================

# Rendered ball radius and floor impact height [m].
BALL_RADIUS = 0.11


# ============================================================
# SIMULATION TIMING
# ============================================================

# Fixed deterministic simulation step [s].
SIMULATION_DT = 1.0 / 60.0
# Multiplier applied to simulated time by the interactive animation [-].
ANIMATION_SPEED = 1.0
# Duration for which a scored point is displayed [s].
POINT_DISPLAY_DURATION = 1.25
# Points required to win a game-only or analysis match.
GAME_TARGET_SCORE = 21
# Number of consecutive seeded games run by --analysis.
ANALYSIS_GAME_COUNT = 50
# Number of complete games in the interactive best-of study.
INTERACTIVE_BEST_OF_GAMES = 7
# Number of Best-of-7 sessions in the interactive Tournament mode.
INTERACTIVE_TOURNAMENT_SESSIONS = 5
# Tile-neighbour radius reserved around every Tournament placement.
INTERACTIVE_TOURNAMENT_TILE_RADIUS = 1
# Points required to win one animated King of the Hill round.
INTERACTIVE_KING_OF_HILL_TARGET_SCORE = 2
# Streak-winning positions reserve this many tiles in every direction.
INTERACTIVE_KING_OF_HILL_WINNER_TILE_RADIUS = 2
# Minimum lead required to win an interactive game at or beyond 21 points.
INTERACTIVE_WIN_BY_POINTS = 2
# Position sampling interval for interactive heat maps [s].
INTERACTIVE_HEATMAP_SAMPLE_INTERVAL = 0.25
# Placement resolution: two tiles per physical metre on each axis.
INTERACTIVE_PLACEMENT_TILES_PER_METRE = 2
# Placement tiles along the width and along each 9 m team half.
INTERACTIVE_PLACEMENT_TILES_PER_AXIS = int(
    round(COURT_WIDTH * INTERACTIVE_PLACEMENT_TILES_PER_METRE)
)
# Distance moved by one setup-editor arrow-key press [m].
INTERACTIVE_POSITION_KEY_STEP = COURT_WIDTH / INTERACTIVE_PLACEMENT_TILES_PER_AXIS
# Time used to reveal one point on the Best-of-7 scoreboard [s].
INTERACTIVE_SCORE_POINT_INTERVAL = 0.20
# Duration of the winner-side pulse after every series game [s].
INTERACTIVE_WIN_ANIMATION_DURATION = 0.90
# Duration of the final championship banner and confetti sequence [s].
INTERACTIVE_SERIES_CELEBRATION_DURATION = 4.0
# Refresh rate for smooth scoreboard transitions [frames/s].
INTERACTIVE_SCOREBOARD_FPS = 30
# Points required for every formation-optimization evaluation.
OPTIM_GAME_TARGET_SCORE = 500
# Default number of bounded least-squares optimization epochs.
OPTIM_DEFAULT_EPOCHS = 5
# Team A's optimization-only starting formation. Players begin just inside the
# net at the left, centre, and right so the solver does not inherit an already
# settled tactical formation.
OPTIM_INITIAL_TEAM_A_POSITIONS = [
    (2.0, NET_Y - PLAYER_BOUNDARY_MARGIN),
    (COURT_WIDTH / 2.0, NET_Y - PLAYER_BOUNDARY_MARGIN),
    (7.0, NET_Y - PLAYER_BOUNDARY_MARGIN),
]
# Fixed enemy formation used only during Team A position optimization. This is
# the 180-degree global-coordinate mirror of the optimized Team A formation
# [(2.0, 3.0), (5.0, 7.2), (7.0, 3.0)].
OPTIM_ENEMY_TEAM_B_POSITIONS = [
    (7.0, 15.0),
    (4.0, 10.8),
    (2.0, 15.0),
]
# Solver objective calls allowed within each epoch.
OPTIM_FUNCTION_EVALUATIONS_PER_EPOCH = 2
# Absolute position perturbation used to estimate the local Jacobian [m].
OPTIM_FINITE_DIFFERENCE_STEP = 0.50
# Simulation-time safety deadline for one 500-point optimization game [s].
OPTIM_MAX_SIMULATED_SECONDS = 100_000.0
# Player-position sampling interval for optimization heat maps [s].
OPTIM_HEATMAP_SAMPLE_INTERVAL = 0.25
# Gaussian heat-map smoothing standard deviation [bins].
OPTIM_HEATMAP_SMOOTHING_SIGMA = 1.50
# Leading-team point interval between optimization standing reports.
OPTIM_PROGRESS_SCORE_INTERVAL = 100
# Interval between shared field-coverage samples [s].
COVERAGE_SAMPLE_INTERVAL = 0.25
# Equidistant grid cells across one 9 m court axis.
COVERAGE_GRID_AXIS_BINS = 45
# Movement time represented by the tactical coverage envelope [s].
COVERAGE_MOVEMENT_HORIZON = 1.0
# Minimum reset delay; release also waits until every player is home [s].
RALLY_RESET_DURATION = 1.20
# Hold time after a ball contact before that player starts home [s].
PLAYER_RETURN_DELAY = 3.5
# Pause before launching the first incoming start ball [s].
INITIAL_RALLY_DELAY = 0.70
# Horizontal start-ball coordinate [m].
INITIAL_BALL_START_X = COURT_WIDTH / 2.0
# Start-ball source depth inside the opposite half [m from net].
INITIAL_BALL_START_DISTANCE_FROM_NET = 3.0
# Start-ball launch height [m].
INITIAL_BALL_START_HEIGHT = 2.10
# Extra parabolic height of the incoming start ball [m].
INITIAL_BALL_ARC_HEIGHT = 1.0
# Wall-clock-synchronised interactive refresh target [frames/s].
RENDER_FPS = 20
# Saved MP4 playback frame rate [frames/s].
VIDEO_FPS = 20
# Saved MP4 frame resolution multiplier [dots/inch].
VIDEO_DPI = 90
# Saved MP4 target video bitrate [kbit/s].
VIDEO_BITRATE_KBPS = 1800
# Interval between stored trajectory samples [s].
TRAJECTORY_SAMPLE_INTERVAL = 0.05


# ============================================================
# VISUALIZATION
# ============================================================

# Draw all 81 attack cells.
SHOW_ATTACK_GRID = False
# Colour occupied/excluded/valid attack cells when the grid is visible.
SHOW_INVALID_ATTACK_TILES = False
# Highlight the most recently selected attack tile.
SHOW_SELECTED_ATTACK_TILE = False
# Draw each player's current movement target.
SHOW_PLAYER_TARGETS = False
# Draw dynamic R/S/A labels beside players.
SHOW_ROLE_LABELS = True
# Draw the predicted attack impact point.
SHOW_IMPACT_POINT = False
# Draw the running score.
SHOW_SCORE = True
# Draw the explicit rally state.
SHOW_STATE_TEXT = True
# Draw selected grid index and fixed flight duration.
SHOW_ATTACK_INFORMATION = False
# Draw the complete sampled ball path in saved and interactive plots.
SHOW_BALL_TRAJECTORY = True
# Draw the complete sampled path of every player.
SHOW_PLAYER_TRAJECTORIES = True
# Interactive window size [inches].
FIGURE_SIZE = (8.2, 10.0)
# Extra plot margin beyond court lines [m].
VIEW_MARGIN = 0.65
# Team A display colour.
TEAM_A_COLOR = "#2474d2"
# Team B display colour.
TEAM_B_COLOR = "#d94a4a"
# Court surface display colour.
COURT_COLOR = "#e5ae69"
# Ball display colour.
BALL_COLOR = "#ffeb4d"
# Player marker area [points^2].
PLAYER_MARKER_SIZE = 390
# Ball marker area at floor level [points^2].
BALL_MARKER_SIZE = 105
# Extra ball marker area per metre of height [points^2/m].
BALL_HEIGHT_SIZE_SCALE = 25
# Colour of the earliest ball trajectory segment.
BALL_TRAJECTORY_START_COLOR = "#7030a0"
# Colour of the latest ball trajectory segment.
BALL_TRAJECTORY_END_COLOR = "#ffd400"
# Ball trajectory line width [points].
BALL_TRAJECTORY_LINE_WIDTH = 2.4
# Ball trajectory opacity [0, 1].
BALL_TRAJECTORY_ALPHA = 0.82
# Player trajectory line width [points].
PLAYER_TRAJECTORY_LINE_WIDTH = 1.5
# Player trajectory opacity [0, 1].
PLAYER_TRAJECTORY_ALPHA = 0.38
# Colour toward which both teams' latest player paths fade.
PLAYER_TRAJECTORY_END_COLOR = "#111111"
# Saved smoke-render image resolution [dots/inch].
SCREENSHOT_DPI = 120


# ============================================================
# RUN OUTPUT
# ============================================================

# Folder below volley_cinema in which every CLI run is recorded.
RUN_OUTPUT_FOLDER = "outputs"
# Timestamp format used in unique run-directory names.
RUN_DIRECTORY_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
# Machine-readable final run summary filename.
RUN_SUMMARY_FILENAME = "summary.json"
# Ordered rally event log filename.
RUN_EVENT_LOG_FILENAME = "events.jsonl"
# Snapshot of the uppercase parameters used by the run.
RUN_PARAMETER_SNAPSHOT_FILENAME = "params.json"


# ============================================================
# RANDOMNESS
# ============================================================

# Seed for attack sampling, target jitter, and receive failures.
RANDOM_SEED = 42


def validate() -> None:
    """Fail early when a presentation parameter set is internally invalid."""
    if COURT_WIDTH <= 0.0 or COURT_LENGTH <= 0.0:
        raise ValueError("Court dimensions must be positive")
    if ATTACK_GRID_SIZE <= 0:
        raise ValueError("ATTACK_GRID_SIZE must be positive")
    if ATTACK_TARGET_JITTER < 0.0:
        raise ValueError("ATTACK_TARGET_JITTER cannot be negative")
    flight_durations = {
        "ATTACK_FLIGHT_DURATION": ATTACK_FLIGHT_DURATION,
        "PASS_FLIGHT_DURATION": PASS_FLIGHT_DURATION,
        "SET_FLIGHT_DURATION": SET_FLIGHT_DURATION,
        "START_BALL_FLIGHT_DURATION": START_BALL_FLIGHT_DURATION,
    }
    for name, duration in flight_durations.items():
        if duration <= 0.0:
            raise ValueError(f"{name} must be positive")
    if CONTACT_DISTANCE_FAIL <= CONTACT_DISTANCE_GOOD:
        raise ValueError("Contact failure distance must exceed good distance")
    reach_bounds = (
        (SMALL_REACH_DISTANCE_GOOD, SMALL_REACH_DISTANCE_FAIL),
        (CONTACT_DISTANCE_GOOD, CONTACT_DISTANCE_FAIL),
        (LONG_REACH_DISTANCE_GOOD, LONG_REACH_DISTANCE_FAIL),
    )
    if any(fail <= good for good, fail in reach_bounds):
        raise ValueError(
            "Every reach profile requires fail distance above good distance"
        )
    if not (
        SMALL_REACH_DISTANCE_GOOD < CONTACT_DISTANCE_GOOD < LONG_REACH_DISTANCE_GOOD
        and SMALL_REACH_DISTANCE_FAIL < CONTACT_DISTANCE_FAIL < LONG_REACH_DISTANCE_FAIL
    ):
        raise ValueError("Reach profiles must be ordered small < normal < long")
    if TRAJECTORY_SAMPLE_INTERVAL <= 0.0:
        raise ValueError("TRAJECTORY_SAMPLE_INTERVAL must be positive")
    if GAME_TARGET_SCORE <= 0 or ANALYSIS_GAME_COUNT <= 0:
        raise ValueError("Game target score and analysis game count must be positive")
    if INTERACTIVE_BEST_OF_GAMES <= 0 or INTERACTIVE_BEST_OF_GAMES % 2 == 0:
        raise ValueError("INTERACTIVE_BEST_OF_GAMES must be a positive odd number")
    if (
        INTERACTIVE_TOURNAMENT_SESSIONS <= 0
        or INTERACTIVE_TOURNAMENT_SESSIONS % 2 == 0
    ):
        raise ValueError(
            "INTERACTIVE_TOURNAMENT_SESSIONS must be a positive odd number"
        )
    if INTERACTIVE_TOURNAMENT_TILE_RADIUS < 0:
        raise ValueError("INTERACTIVE_TOURNAMENT_TILE_RADIUS cannot be negative")
    if INTERACTIVE_KING_OF_HILL_TARGET_SCORE <= 0:
        raise ValueError("INTERACTIVE_KING_OF_HILL_TARGET_SCORE must be positive")
    if INTERACTIVE_KING_OF_HILL_WINNER_TILE_RADIUS < 0:
        raise ValueError(
            "INTERACTIVE_KING_OF_HILL_WINNER_TILE_RADIUS cannot be negative"
        )
    if INTERACTIVE_WIN_BY_POINTS <= 0:
        raise ValueError("INTERACTIVE_WIN_BY_POINTS must be positive")
    if INTERACTIVE_HEATMAP_SAMPLE_INTERVAL <= 0.0:
        raise ValueError("INTERACTIVE_HEATMAP_SAMPLE_INTERVAL must be positive")
    if INTERACTIVE_PLACEMENT_TILES_PER_AXIS <= 0:
        raise ValueError("INTERACTIVE_PLACEMENT_TILES_PER_AXIS must be positive")
    if INTERACTIVE_POSITION_KEY_STEP <= 0.0:
        raise ValueError("INTERACTIVE_POSITION_KEY_STEP must be positive")
    if INTERACTIVE_SCORE_POINT_INTERVAL <= 0.0:
        raise ValueError("INTERACTIVE_SCORE_POINT_INTERVAL must be positive")
    if INTERACTIVE_WIN_ANIMATION_DURATION <= 0.0:
        raise ValueError("INTERACTIVE_WIN_ANIMATION_DURATION must be positive")
    if INTERACTIVE_SERIES_CELEBRATION_DURATION <= 0.0:
        raise ValueError("INTERACTIVE_SERIES_CELEBRATION_DURATION must be positive")
    if INTERACTIVE_SCOREBOARD_FPS <= 0:
        raise ValueError("INTERACTIVE_SCOREBOARD_FPS must be positive")
    if (
        OPTIM_GAME_TARGET_SCORE <= 0
        or OPTIM_DEFAULT_EPOCHS <= 0
        or OPTIM_FUNCTION_EVALUATIONS_PER_EPOCH <= 0
    ):
        raise ValueError("Optimization score and epoch controls must be positive")
    if OPTIM_FINITE_DIFFERENCE_STEP <= 0.0:
        raise ValueError("OPTIM_FINITE_DIFFERENCE_STEP must be positive")
    if OPTIM_MAX_SIMULATED_SECONDS <= 0.0:
        raise ValueError("OPTIM_MAX_SIMULATED_SECONDS must be positive")
    if OPTIM_HEATMAP_SAMPLE_INTERVAL <= 0.0:
        raise ValueError("OPTIM_HEATMAP_SAMPLE_INTERVAL must be positive")
    if OPTIM_HEATMAP_SMOOTHING_SIGMA <= 0.0:
        raise ValueError("OPTIM_HEATMAP_SMOOTHING_SIGMA must be positive")
    if OPTIM_PROGRESS_SCORE_INTERVAL <= 0:
        raise ValueError("OPTIM_PROGRESS_SCORE_INTERVAL must be positive")
    if COVERAGE_SAMPLE_INTERVAL <= 0.0:
        raise ValueError("COVERAGE_SAMPLE_INTERVAL must be positive")
    if COVERAGE_GRID_AXIS_BINS <= 0 or COVERAGE_MOVEMENT_HORIZON <= 0.0:
        raise ValueError("Coverage grid and movement horizon must be positive")
    if (
        SMART_DEFENCE_HOME_RADIUS <= 0.0
        or SMART_DEFENCE_GRID_STEP <= 0.0
        or SMART_DEFENCE_COVERAGE_STEP <= 0.0
        or SMART_DEFENCE_COVERAGE_HORIZON <= 0.0
        or SMART_DEFENCE_BALL_SIGMA <= 0.0
        or SMART_DEFENCE_BALL_WEIGHT < 0.0
    ):
        raise ValueError("Smart-defence distances, grids, and weights are invalid")
    if not (0.0 <= CONTACT_MIN_FAIL_PROBABILITY <= CONTACT_MAX_FAIL_PROBABILITY <= 1.0):
        raise ValueError("Contact probabilities must be ordered inside [0, 1]")
    if len(TEAM_A_DEFAULT_POSITIONS) != 3 or len(TEAM_B_DEFAULT_POSITIONS) != 3:
        raise ValueError("Exactly three default positions are required per team")
    if (
        len(OPTIM_INITIAL_TEAM_A_POSITIONS) != 3
        or len(OPTIM_ENEMY_TEAM_B_POSITIONS) != 3
    ):
        raise ValueError("Exactly three optimization positions are required per team")
    valid_profiles = {"small", "normal", "long"}
    for profiles in (TEAM_A_REACH_PROFILES, TEAM_B_REACH_PROFILES):
        if len(profiles) != 3 or any(
            profile not in valid_profiles for profile in profiles
        ):
            raise ValueError("Each team requires three valid reach profiles")
    output_folder = Path(RUN_OUTPUT_FOLDER)
    if (
        output_folder.is_absolute()
        or not output_folder.parts
        or ".." in output_folder.parts
    ):
        raise ValueError("RUN_OUTPUT_FOLDER must stay inside volley_cinema")
