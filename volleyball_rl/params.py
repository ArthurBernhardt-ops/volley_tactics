"""Central editable parameters for the geometry-only volleyball prototype."""

from __future__ import annotations

import math

# Court coordinates use x across the court and y along its length. Team A owns
# y <= NET_Y and faces +y; Team B owns y >= NET_Y and faces -y.
COURT_WIDTH = 9.0
COURT_LENGTH = 18.0
HALF_COURT_LENGTH = COURT_LENGTH / 2.0
NET_Y = HALF_COURT_LENGTH

# "Court maximum" replaces literal infinity in forward ball-play sectors.
MAX_COURT_REACH = math.hypot(COURT_WIDTH, COURT_LENGTH)

# Movement envelope: one lateral semi-axis and distinct forward/backward axes.
PLAYER_FORWARD_SPEED = 4.0
PLAYER_LATERAL_SPEED_RATIO = 0.70
PLAYER_BACKWARD_SPEED_RATIO = 0.50

# Passing directional reach profile.
PASS_FORWARD_FULL_REACH_ANGLE_DEG = 30.0
PASS_LATERAL_REFERENCE_ANGLE_DEG = 90.0
PASS_BACKWARD_ANGLE_DEG = 180.0
PASS_FORWARD_REACH_MODE = "court_max"
PASS_LATERAL_REACH_FIELD_WIDTHS = 1.0
PASS_BACKWARD_REACH_FIELD_WIDTHS = 1.0 / 3.0
PASS_REACH_INTERPOLATION = "smoothstep"

# Attacking starts with the same values but remains independently tunable.
ATTACK_FORWARD_FULL_REACH_ANGLE_DEG = 30.0
ATTACK_LATERAL_REFERENCE_ANGLE_DEG = 90.0
ATTACK_BACKWARD_ANGLE_DEG = 180.0
ATTACK_FORWARD_REACH_MODE = "court_max"
ATTACK_LATERAL_REACH_FIELD_WIDTHS = 1.0
ATTACK_BACKWARD_REACH_FIELD_WIDTHS = 1.0 / 3.0
ATTACK_REACH_INTERPOLATION = "smoothstep"

BALL_TARGET_OVERREACH_BEHAVIOR = "clip"  # Supported: "clip", "reject".

# Fixed-step tactical rally simulation. This deliberately matches the team PPO
# decision interval: the simulator has straight endpoint flights and no
# aerodynamics that would justify ten smaller integration-only substeps.
SIM_DT = 0.5
MAX_RALLY_SECONDS = 120.0
MAX_RALLY_STEPS = round(MAX_RALLY_SECONDS / SIM_DT)
SERVE_BALL_SPEED = 14.0
PASS_BALL_SPEED = 8.0
ATTACK_BALL_SPEED = 16.0

# Rally initialization. New rallies start with a neutral free ball launched
# from court center toward a uniformly sampled point in either team's back
# third. ``SERVE_BALL_SPEED`` remains only for loading/replaying legacy data;
# no current match or training path asks a player to serve.
INITIAL_BALL_MODE = "center_free_ball"
INITIAL_FREE_BALL_SPEED = 2.0
INITIAL_FREE_BALL_BACK_THIRD_FRACTION = 1.0 / 3.0

# Optional target execution noise is applied only after Prompt-2 reach
# validation/clipping. It is therefore the controlled source of in/out error.
ENABLE_TARGET_NOISE = False
SERVE_TARGET_STD = 0.20
PASS_TARGET_STD = 0.12
ATTACK_TARGET_STD = 0.25

# A ball can only be played when a player is within 0.30 m of its realized
# contact/landing point. Keep the optional margin at zero so the configured
# radius is the complete eligibility threshold, not merely its visible part.
PLAYER_CONTACT_RADIUS = 0.30
PLAYER_REACTION_MARGIN = 0.0
ALLOW_CONSECUTIVE_PLAYER_CONTACTS = False

# Low-level reception assistance. One legal receiver is locked per incoming
# flight and follows the normal movement envelope toward the realized endpoint.
ENABLE_INTERCEPTION_ASSIST = True

# Team-level PPO interface. A decision is held over fixed Prompt-3 physics steps.
PPO_DECISION_INTERVAL_SECONDS = 0.5
PPO_DECISION_SUBSTEPS = round(PPO_DECISION_INTERVAL_SECONDS / SIM_DT)
PPO_N_ENVS = 4
PPO_MIN_TARGET_AGGRESSION = 0.25
PPO_LEARNING_RATE = 3.0e-4
PPO_N_STEPS = 512
PPO_BATCH_SIZE = 256
PPO_N_EPOCHS = 10
PPO_GAMMA = 0.99
PPO_GAE_LAMBDA = 0.95
PPO_CLIP_RANGE = 0.20
PPO_ENT_COEF = 0.01
PPO_VF_COEF = 0.50
PPO_MAX_GRAD_NORM = 0.50
PPO_TOTAL_TIMESTEPS = 262_144  # Main-policy transitions in the default trainer.
PPO_SEED = 0
PPO_ALTERNATING_BLOCK_STEPS = 16_384
PPO_NETWORK_ARCH = (256, 256)
PPO_EVALUATION_RALLIES = 128
PPO_SCRIPTED_EVALUATION_RALLIES = 64
PPO_CHECKPOINT_EVERY_ROUNDS = 1
PPO_START_POSITION_JITTER = 0.10
PPO_EARLIER_REFERENCE_LIMIT = 3
PPO_COLLAPSE_SCORE_RATE = 0.10
PPO_COLLAPSE_EVALUATIONS = 3

# Recurrent single-learner self-play. PPO receives one observation/action every
# PPO_DECISION_INTERVAL_SECONDS even though physics advances at SIM_DT.
USE_LSTM = True
USE_SELF_PLAY = True
LSTM_HIDDEN_SIZE = 128
LSTM_NUM_LAYERS = 1
ACTOR_ENCODER_SIZE = 128
CRITIC_ENCODER_SIZE = 128
ACTOR_HIDDEN_SIZES = (128, 128)
CRITIC_HIDDEN_SIZES = (128, 128)
PPO_HISTORY_SECONDS = 10.0
PPO_BPTT_SECONDS = 10.0

OPPONENT_SNAPSHOT_INTERVAL = 20
MAX_OPPONENT_SNAPSHOTS = 50
OPPONENT_PROB_LATEST = 0.50
OPPONENT_PROB_HISTORICAL = 0.30
OPPONENT_PROB_CURRENT = 0.10
OPPONENT_PROB_RANDOM = 0.10
RANDOMIZE_LEARNER_SIDE = True

SELF_PLAY_EVAL_INTERVAL = 10
SELF_PLAY_EVAL_RALLIES = 16
TRAJECTORY_PLOT_INTERVAL = 10
TRAJECTORY_PLOT_INITIAL = True
TRAJECTORY_PLOT_FINAL = True
TRAJECTORY_EVALUATION_DETERMINISTIC = True
TRAJECTORY_EVAL_OPPONENT = "fixed_baseline"

# The only rewards exposed by the PPO-ready wrapper.
REWARD_SCORE = 1.0
REWARD_SUCCESSFUL_CONTACT = 0.02
REWARD_CONCEDE = -0.5
REWARD_TIMEOUT = 0.0

# Simple mirrored reset formations; no tactical role assumptions are encoded.
RESET_POSITION_JITTER = 0.0
PLAYERS_PER_TEAM = 3
TEAM_A_START_POSITIONS = (
    (COURT_WIDTH * 0.25, HALF_COURT_LENGTH * 0.50),
    (COURT_WIDTH * 0.50, HALF_COURT_LENGTH * 0.50),
    (COURT_WIDTH * 0.75, HALF_COURT_LENGTH * 0.50),
)
TEAM_B_START_POSITIONS = tuple(
    (COURT_WIDTH - x, COURT_LENGTH - y) for x, y in TEAM_A_START_POSITIONS
)

# Interpretable baseline-policy configuration. Positions are canonical
# team-local ``(lateral, forward)`` coordinates with the net at forward 0.
BALL_CHASER_AGGRESSIVENESS = 1.0
BALL_CHASER_FORMATION = ((-0.8, -5.5), (0.0, -9.0), (0.8, -5.5))
BALL_CHASER_SERVER_INDEX = 1
BALL_CHASER_RETURN_TARGET = (0.0, 6.5)

TACTICAL_MOVEMENT_AGGRESSIVENESS = 0.90
TACTICAL_RECEPTION_FORMATION = ((-3.0, -5.8), (0.0, -6.6), (3.0, -5.8))
TACTICAL_SERVE_FORMATION = ((-2.8, -5.0), (0.0, -9.0), (2.8, -5.0))
TACTICAL_SERVER_INDEX = 1
TACTICAL_RECEPTION_ZONES = ((-3.0, -5.2), (0.0, -6.0), (3.0, -5.2))
TACTICAL_SETTING_SUPPORT_TARGET = (0.0, -2.3)
TACTICAL_ATTACK_LANE_TARGETS = ((-2.7, -1.2), (2.7, -1.2))
TACTICAL_DEFENSE_TARGETS = ((-2.8, -5.0), (0.0, -2.4), (2.8, -5.0))
TACTICAL_SERVE_TARGET_ZONES = ((-3.2, 7.5), (0.0, 8.0), (3.2, 7.5))
TACTICAL_ATTACK_TARGET_ZONES = (
    (-3.4, 7.2),
    (0.0, 8.0),
    (3.4, 7.2),
    (-2.8, 4.5),
    (2.8, 4.5),
)
TACTICAL_OPEN_SPACE_DISTANCE_WEIGHT = 1.0
TACTICAL_TARGET_DEPTH_WEIGHT = 0.08
TACTICAL_RECEIVER_DISTANCE_WEIGHT = 1.0
TACTICAL_RECEIVER_CENTRALITY_WEIGHT = 0.08

# Backward-compatible name used by the Prompt-2 environment API.
MAX_EPISODE_STEPS = MAX_RALLY_STEPS
