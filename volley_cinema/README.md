# Volleyball Cinema

`volley_cinema` is a deterministic/scripted 3v3 tactics visualization for
presentations. It has no observation or action spaces, reward, policy, neural
network, PPO, checkpoint, or training loop. The only formation input is the six
default positions near the top of [`params.py`](params.py); the controller runs
`receive -> pass -> set -> attack -> return home` automatically.

## Launch

Run from the `volley_tactics` repository root:

```bash
python -m volley_cinema.main
python -m volley_cinema.main --seed 42
python -m volley_cinema.main --run_only_game --seed 42
python -m volley_cinema.main --analysis --seed 0
python -m volley_cinema.main --optim --seed 42 --epoch 5 \
  --team-a small normal tall --team-b tall normal small
python -m volley_cinema.main --interactive
python -m volley_cinema.main --interactive --profile
python -m volley_cinema.main --interactive --smartdefence
```

`--run_only_game` performs no rendering, creates no run folder, and advances the
simulation until either team reaches 21. Its only standard output is the final
score, for example `BLUE 21 : 17 RED`. The initial slow ball is sent to Team A or
Team B with a reproducible seeded random choice.

`--analysis` runs 50 non-visual games using consecutive seeds beginning with
`--seed`. It prints aggregate opening-court, winner, failed receiver/setter/
attacker contact, reach-profile attempt/failure-rate, out-ball, and
opening/winner correlation statistics. It also reports each team's average
reach-area coverage and whether the team with greater coverage tended to win.
A JSON report containing those aggregates, the coverage/winner correlation,
per-player metrics, and every individual game's data is saved under
`volley_cinema/outputs/`.

`--optim` uses bounded SciPy least squares to optimize only Team A's three
default `(x, y)` positions. Team A starts from
`OPTIM_INITIAL_TEAM_A_POSITIONS`, with players 1, 2, and 3 just inside the net
at the left, centre, and right. Team B stays at the optimization-only fixed
formation `OPTIM_ENEMY_TEAM_B_POSITIONS`. The
three values after `--team-a` and `--team-b` configure players 1, 2, and 3 in
that order; each value is `small`, `normal`, or `tall`. Every objective
evaluation is one deterministic game to 500 points using the same seed, and its
scalar outcome is `Team A score - Team B score`. `--epoch` controls the number
of least-squares iterations and defaults to five.

While optimization runs, the terminal reports the baseline or current epoch,
the evaluated-formation step within that epoch, and the live BLUE–RED standing
whenever the leading team crosses another 100-point interval. It then prints
the completed 500-point evaluation difference and the epoch's current/best
result with its plot path. `OPTIM_PROGRESS_SCORE_INTERVAL` changes the standing
report interval.

Each epoch saves one PNG with the current formation and reach circles, a
Gaussian-smoothed player-position heat map, a Gaussian-smoothed volleyball
impact map, and the average one-second tactical coverage value. The impact map
includes only the ball location of events that actually scored a point. The
plots, best evaluated formation, complete
evaluation history, and solver diagnostics are grouped in one timestamped
`optim_*` directory under `volley_cinema/outputs/`. This is intentionally
computationally heavy; epoch count, finite-difference step, sampling interval,
and smoothing are configurable in `params.py`.

`--interactive` opens a court editor. All six Normal-reach players initially sit
in a neutral staging area left of the court, so no default formation suggests a
strategy. Select A1–A3 or B1–B3, select Small, Normal, or Large reach, then click
the selected player's own court half to set its default position. Arrow keys
fine-tune the selected player by exactly half a metre per press. Mouse placement
uses the same precision: each 9 x 9 m team half is a visible 18 x 18 grid with
two tiles per metre, and clicks snap to the nearest tile center. A game cannot
begin until all six players are on court. From the editor,
choose an animated game to 21 or a Best-of-7 series. The series stops immediately
when one team earns its fourth game win. Choosing New game returns all six
players to the neutral left staging area. When a game or series finishes, the
result screen offers New game, a player-position density/average/reach view, and
a scoring-impact heat map with the configured default positions. Interactive
games always use fresh system-random seeds; `--seed` does not make this mode
repeat a previous game.

The setup screen also offers Tournament without requiring an initial formation.
A Tournament is a best-of-five collection of Best-of-7 sessions and ends when
BLUE or RED wins three sessions. Before every session all six players return to
the staging area, and each player must receive a fresh legal home position by a
court click or the `random_position` button. A team's prior Tournament tiles and
their complete one-tile neighbour rings remain blocked in later sessions. Every
current opposing placement also blocks its 180-degree mirrored tile and that
tile's neighbour ring. Blocked tiles are tinted on the court and both manual and
random placement use the same validity check. Session results retain the normal
Best-of-7 scoreboard and heat-map views; the final screen lists every session
winner and all six formations.

King of the Hill is a separate ongoing interactive mode. Every round stages all
six players for a new formation and then runs one animated game to two points.
There is no mirrored-opponent block. The winning team's three positions and a
complete two-tile ring around each are unavailable to that team in the next
round. Those blocked formations accumulate while the same team maintains its
winning streak; when the other team wins, the block history switches to the new
winner and begins again. The round result provides heat maps, the next-position
action, and a return to setup. Animated play shows a large boxed score in a
dedicated column beside the court.

Interactive games use the volleyball two-point rule: a team must reach at least
21 points and lead by two. Thus 21–19 ends a game, 21–20 continues, and deuce
scores finish at 22–20, 23–21, and so on. This rule applies to both the animated
game and every game in the Best-of-7 series; non-interactive modes retain their
existing target-score behavior.

Adding `--profile` to `--interactive` replaces the simple maximum-reach circles
in the setup editor and player-position analysis with each player's total
tactical profile. Its outline combines one second of the configured asymmetric
forward/lateral/backward velocity envelope with that player's maximum reach and
is mirrored to the direction in which each team faces.

The player-position analysis also contains field coverage. Every 0.25 seconds,
the simulator builds each player's one-second directional movement envelope
from the configured forward, lateral, and backward speeds, then expands it by
that player's maximum reach. The three regions are unioned on the team's own
9 x 9 m half, so teammate overlap counts only once and out-of-court area does
not count. The result is averaged over time and shown as one value per team in
square metres and as a fraction of the 81 m² half. The same measurements are
stored in ordinary run summaries, analysis reports, and optimization epochs.

The Best-of-7 presentation replays each simulated game's real point sequence on
a persistent blue/red scoreboard at one point every 0.2 seconds. It shows the
current game score and series standing, updates after every game, and plays a
smooth pulse animation on that game's winning side. The series winner receives
a longer championship sequence with a gold champion banner, falling confetti,
and repeated winner-side illumination. The scoreboard reuses its artists instead
of rebuilding the figure, which keeps the display fluid.

The interactive view uses the repository's Matplotlib dependency. A deterministic
headless run and a one-frame render are also available:

```bash
python -m volley_cinema.main --headless --seconds 120 --seed 42
MPLBACKEND=Agg python -m volley_cinema.main --seconds 45 --screenshot final_frame.png
MPLBACKEND=Agg python -m volley_cinema.main --seconds 18 --video example.mp4
```

Every invocation creates a unique timestamped directory under
`volley_cinema/outputs/`. It contains `summary.json`, `events.jsonl`, and
`params.json`; a requested screenshot is placed in that same directory. This
keeps all cinema run products within the module regardless of the launch working
directory.

Interactive playback is wall-clock synchronized by default. Physics remains at
60 Hz while the view targets 20 frames per second. If drawing a frame takes too
long, the simulator catches up the missing physics steps on the next frame, so
the rally remains at real-time speed instead of becoming slow motion.

## Coordinates and reuse

The module retains the repository convention: global `x` is horizontal across
the 9 m court and global `y` is longitudinal along the 18 m court. The net is at
`y = 9 m`. Team A owns `0 <= y <= 9` and faces `+y`; Team B owns
`9 <= y <= 18` and faces `-y`. All physical values use metres and seconds.

The implementation directly reuses `volleyball_rl.geometry.Team`, its mirrored
local/global transforms, and the asymmetric directional speed envelope in
`volleyball_rl.player`. The package facade now loads optional environment
objects lazily, so these generic utilities do not pull in Gym, PettingZoo, or
training code. The court drawing style and Matplotlib stack follow the existing
diagnostic visualization. The old `Ball` was deliberately not reused: it is a
2D straight-flight tactical state, whereas this presentation needs visibly
different 3D parabolic pass, set, and attack arcs.

## Scripted rally

`RallyController.phase` is an explicit `RallyPhase` state machine:

```text
INITIAL_DELAY -> START_BALL -> RECEIVE -> PASS_TO_SETTER
              -> SET_TO_ATTACKER -> ATTACK -> RECEIVE -> ...

failed RECEIVE / SET / ATTACK contact -> POINT -> RESET -> START_BALL
```

The start ball begins three metres inside the opposite half, rather than on the
net. It is an incoming ball, not an immediate attack by the starting team. The
starting team therefore assigns roles and completes receive -> pass -> set before
launching its first attack. The same start-ball sequence is used after a point.
After scoring, the reset state waits until all six players have physically
reached their default positions before releasing the next start ball. The first
start-ball receiving side is chosen randomly from the game seed. Every later
start ball alternates to the other side, regardless of which team won the
previous point.

When an attack is launched, its floor impact is already known. The player nearest
that impact is receiver. Of the two players left, the one currently closest to
the net becomes setter; the untouched third player becomes attacker. Roles are
recalculated on every incoming ball. There is no blocking.

During the incoming flight, only the receiver leaves formation for the impact
point. Setter and attacker recover toward their default positions if necessary.
At receiver contact, only the setter begins its preparation run. The attacker
continues toward or waits at its default position until setter contact; only then
does the attacker begin its approach. Preparation `x` coordinates still come
from each player's individual default position.

After each contact, the touching receiver, setter, or attacker holds its contact
position for `PLAYER_RETURN_DELAY`, then starts moving back to its default
position. This delayed return is independent for each player. This remains the
default behavior when no defensive strategy flag is supplied.

`--smartdefence` replaces only those default-position returns. If a player is
more than 4 m from its configured default, it first moves to the boundary of the
4 m home-radius. It then moves to a ball-aware defensive target that always
stays inside that radius. Each target lies on a circular arc centered on the
predicted attack impact and passing through that player's configured default
position. The configured player closest to the net is planned first and prefers
the front third; the other two prefer the back third. Within those arc segments,
the three targets are selected together to maximize their unioned one-second
movement-plus-reach coverage, with extra weight near the predicted impact and
minimum player separation. This exploits the faster forward movement envelope
while retaining the original formation as a hard positional constraint. Point resets,
delayed contact returns, interactive modes, analysis, headless runs, screenshots,
videos, and `--run_only_game` all honor the flag. Optimization rejects the flag
rather than silently changing its fixed objective. Without `--smartdefence`, no
movement or target-selection behavior changes.

On successful reception, fixed smooth arcs connect receiver to setter and setter
to attacker. Each leg has its own direct duration parameter: attacks use
`ATTACK_FLIGHT_DURATION`, controlled passes use `PASS_FLIGHT_DURATION`, sets use
`SET_FLIGHT_DURATION`, and rally-starting balls use
`START_BALL_FLIGHT_DURATION`. The next attack target is selected only when the
attacker contacts the set.

## Open-court attack grid

Each receiving half is represented by a mirrored 9 x 9 grid of 81 playable cell
centres. Current defender positions are converted to grid indices. Every occupied
cell and its complete eight-neighbour ring are excluded, with overlaps naturally
merged. Sampling is uniform over the remaining cells.

The first fallback admits adjacent cells while retaining occupied-cell
exclusion. If that set is also empty, the second fallback admits every playable
cell. A target therefore always exists. Optional jitter is applied only after
cell selection. The jittered position is not clamped, so an unfortunate random
offset near a boundary can send an attack outside the receiving half.

There is no distance-based ball velocity profile. Every flight leg uses its
dedicated configured duration. Attack arcs are raised automatically when
necessary to clear the configured net height.

## Receive model and scoring

Every receiver, setter, and attacker contact checks player-to-ball distance at
the actual flight endpoint. By default, both teams have three Normal players;
the parameter sheet or interactive editor can assign a Small or Large player to
any slot. Every profile uses its configured comfortable and maximum contact
radius; failure rises linearly between those limits and is guaranteed beyond the
maximum. A miss leaves the ball on the floor, redirects every player home, and
starts another rally after the reset. An uncaught in-bounds ball scores for the
attacking team; an uncaught attack outside the receiving half scores for the
defending team. A defender close enough may still catch an out-bound ball. A
pass, set, or attack can never launch from a player who did not reach the ball.

## Visualization options

The normal view shows court, net, players, role letters, ball height, state, and
score. Complete sampled ball and player trajectories remain visible in both the
live view and final saved plot. The ball path progresses from purple to yellow;
Team A player paths progress from blue to black, and Team B paths from red to
black. `SHOW_ATTACK_GRID`, `SHOW_INVALID_ATTACK_TILES`,
`SHOW_SELECTED_ATTACK_TILE`, `SHOW_PLAYER_TARGETS`, `SHOW_IMPACT_POINT`, and
`SHOW_ATTACK_INFORMATION` enable development overlays. Physics never depends on
the renderer. Headless modes remain reproducible by seed, while interactive mode
deliberately chooses a fresh seed for every game.

## Parameter Reference

Every meaningful tuning value is in `volley_cinema/params.py` and carries a unit
comment. The sections below are a quick index.

### Court and formation

| Parameter | Effect |
|---|---|
| `COURT_WIDTH`, `COURT_LENGTH`, `NET_Y`, `HALF_COURT_LENGTH` | Global playable geometry [m]. |
| `NET_HEIGHT`, `NET_CLEARANCE` | Minimum attack clearance geometry [m]. |
| `ATTACK_GRID_SIZE` | Cells per grid axis; 9 means 81 cells. |
| `ATTACK_EXCLUSION_RADIUS_CELLS` | Neighbourhood excluded around defenders [cells]. |
| `TEAM_A_DEFAULT_POSITIONS`, `TEAM_B_DEFAULT_POSITIONS` | The six tactical homes `(x, y)` [m]. |
| `OPTIM_INITIAL_TEAM_A_POSITIONS` | Team A's left/centre/right optimization seed at the net [m]. |
| `OPTIM_ENEMY_TEAM_B_POSITIONS` | Fixed enemy formation used during Team A optimization [m]. |

### Movement and preparation

| Parameter | Effect |
|---|---|
| `PLAYER_FORWARD_SPEED` | Forward maximum [m/s]. |
| `PLAYER_LATERAL_SPEED_RATIO`, `PLAYER_BACKWARD_SPEED_RATIO` | Directional maximum ratios. |
| `PLAYER_ACCELERATION` | Velocity response [m/s²]. |
| `TARGET_POSITION_TOLERANCE` | Target settle radius [m]. |
| `PLAYER_BOUNDARY_MARGIN` | Player inset from lines/net [m]. |
| `MIN_PLAYER_SEPARATION` | Minimum distinct preparation-target spacing [m]. |
| `SETTER_DISTANCE_FROM_NET`, `ATTACK_PREP_DISTANCE_FROM_NET` | Mirrored offensive depths [m]. |
| `SETTER_HORIZONTAL_OFFSET`, `ATTACKER_HORIZONTAL_OFFSET` | Optional global-x lane offsets [m]. |

### Ball and probability

| Parameter | Effect |
|---|---|
| `ATTACK_TARGET_JITTER` | Uniform target-centre jitter [m]. |
| `PASS_ARC_HEIGHT`, `SET_ARC_HEIGHT`, `ATTACK_ARC_HEIGHT` | Nominal extra arc heights [m]. |
| `RECEIVE_CONTACT_HEIGHT`, `SET_CONTACT_HEIGHT`, `ATTACK_CONTACT_HEIGHT` | Contact heights [m]. |
| `ATTACK_FLIGHT_DURATION` | Incoming attack-to-receiver arrival time [s]. |
| `PASS_FLIGHT_DURATION` | Receiver-to-setter arrival time [s]. |
| `SET_FLIGHT_DURATION` | Setter-to-attacker arrival time [s]. |
| `START_BALL_FLIGHT_DURATION` | Incoming rally-starting ball arrival time [s]. |
| `BALL_RADIUS` | Ball size/floor height [m]. |
| `CONTACT_DISTANCE_GOOD`, `CONTACT_DISTANCE_FAIL` | Normal-profile contact bounds [m]. |
| `SMALL_REACH_DISTANCE_*`, `LONG_REACH_DISTANCE_*` | Small/long profile contact bounds [m]. |
| `TEAM_A_REACH_PROFILES`, `TEAM_B_REACH_PROFILES` | Default reach profiles; all are Normal. |
| `CONTACT_MIN_FAIL_PROBABILITY`, `CONTACT_MAX_FAIL_PROBABILITY` | Shared receiver/setter/attacker failure range `[0, 1]`. |

### Timing, view, and randomness

| Parameter | Effect |
|---|---|
| `SIMULATION_DT` | Fixed integration interval [s]. |
| `ANIMATION_SPEED`, `RENDER_FPS` | Wall-clock playback multiplier and interactive refresh target. |
| `VIDEO_FPS`, `VIDEO_DPI`, `VIDEO_BITRATE_KBPS` | MP4 playback and encoding quality. |
| `TRAJECTORY_SAMPLE_INTERVAL` | Interval between retained ball/player path samples [s]. |
| `POINT_DISPLAY_DURATION`, `RALLY_RESET_DURATION`, `INITIAL_RALLY_DELAY` | State timing [s]. |
| `GAME_TARGET_SCORE`, `ANALYSIS_GAME_COUNT` | Game-only target and analysis batch size. |
| `INTERACTIVE_BEST_OF_GAMES`, `INTERACTIVE_WIN_BY_POINTS`, `INTERACTIVE_HEATMAP_SAMPLE_INTERVAL`, `INTERACTIVE_PLACEMENT_TILES_PER_AXIS`, `INTERACTIVE_POSITION_KEY_STEP` | Interactive series and win rules, heat-map sampling, and mouse/keyboard placement grid. |
| `INTERACTIVE_SCORE_POINT_INTERVAL`, `INTERACTIVE_WIN_ANIMATION_DURATION`, `INTERACTIVE_SERIES_CELEBRATION_DURATION`, `INTERACTIVE_SCOREBOARD_FPS` | Best-of series replay and celebration timing. |
| `OPTIM_GAME_TARGET_SCORE`, `OPTIM_DEFAULT_EPOCHS`, `OPTIM_FUNCTION_EVALUATIONS_PER_EPOCH` | Optimization game length and epoch controls. |
| `OPTIM_FINITE_DIFFERENCE_STEP`, `OPTIM_MAX_SIMULATED_SECONDS` | Position probe distance and per-game safety deadline. |
| `OPTIM_HEATMAP_SAMPLE_INTERVAL`, `OPTIM_HEATMAP_SMOOTHING_SIGMA` | Optimization player sampling and Gaussian smoothing. |
| `OPTIM_PROGRESS_SCORE_INTERVAL` | Leading-team score interval for live optimization standings. |
| `COVERAGE_SAMPLE_INTERVAL`, `COVERAGE_GRID_AXIS_BINS`, `COVERAGE_MOVEMENT_HORIZON` | Tactical-coverage sampling interval, spatial resolution, and movement horizon. |
| `PLAYER_RETURN_DELAY` | Hold after each contact before the toucher starts home [s]. |
| `SMART_DEFENCE_HOME_RADIUS`, `SMART_DEFENCE_GRID_STEP`, `SMART_DEFENCE_COVERAGE_STEP` | Smart-defence home constraint and planning resolutions [m]. |
| `SMART_DEFENCE_COVERAGE_HORIZON`, `SMART_DEFENCE_BALL_WEIGHT`, `SMART_DEFENCE_BALL_SIGMA` | Smart-defence reach horizon and ball-threat weighting. |
| `INITIAL_BALL_START_X`, `INITIAL_BALL_START_DISTANCE_FROM_NET`, `INITIAL_BALL_START_HEIGHT`, `INITIAL_BALL_ARC_HEIGHT` | Incoming start-ball source and arc geometry. |
| `SHOW_*` flags | Toggle score/state and tactical overlays. |
| `FIGURE_SIZE`, `VIEW_MARGIN` | Window dimensions [in] and court margin [m]. |
| `TEAM_A_COLOR`, `TEAM_B_COLOR`, `COURT_COLOR`, `BALL_COLOR` | Presentation palette. |
| `PLAYER_MARKER_SIZE`, `BALL_MARKER_SIZE`, `BALL_HEIGHT_SIZE_SCALE` | Marker sizing [points²]. |
| `BALL_TRAJECTORY_*`, `PLAYER_TRAJECTORY_*` | Time-gradient endpoint colours, widths, and opacity. |
| `SCREENSHOT_DPI` | Saved-frame resolution. |
| `RUN_OUTPUT_FOLDER` | Run root below `volley_cinema`; defaults to `outputs`. |
| `RUN_DIRECTORY_TIMESTAMP_FORMAT` | Timestamp used in unique run folder names. |
| `RUN_SUMMARY_FILENAME`, `RUN_EVENT_LOG_FILENAME`, `RUN_PARAMETER_SNAPSHOT_FILENAME` | Per-run record filenames. |
| `RANDOM_SEED` | Reproducible attack and receive randomness. |

## Tests

```bash
python -m pytest -q tests/test_volley_cinema.py
```

The tests cover grid geometry and both fallbacks, all four flight durations,
randomized opening courts, game-only output, role ordering, contact probability,
court mirroring, default-position influence, trajectory gradients, and complete
exchange cycles.
