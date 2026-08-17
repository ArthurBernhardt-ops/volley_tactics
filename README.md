# Volleyball RL

## Deterministic presentation cinema

The independent [`volley_cinema`](volley_cinema/README.md) module provides a
scripted 3v3 presentation simulation with dynamic receiver/setter/attacker role
assignment, open-court 9 x 9 attack targeting, smooth trajectories, scoring,
and no learned policy or training dependency. Launch it with:

```bash
python -m volley_cinema.main --seed 42
```

This project is starting from the upstream
[`pika-zoo`](https://github.com/helpingstar/pika-zoo) PettingZoo volleyball
environment. The checkout under `external/pika-zoo` is reference/upstream code
and should remain unmodified.

## Development environment

From the project root, create and activate the Conda environment, then install
the local pika-zoo checkout in editable mode:

```bash
conda env create -f environment.yml
conda activate volleyball_rl
pip install -e external/pika-zoo
```

Run the headless random-rollout and PettingZoo Parallel API smoke tests with:

```bash
SDL_VIDEODRIVER=dummy python scripts/test_pikazoo_install.py
```

## Directional geometry foundations

The custom `volleyball_rl` package currently implements only the geometric
foundation for a future 3v3 environment. It uses continuous player-local
movement vectors in `(lateral, forward)` order. Team A faces global `+y`; Team B
faces global `-y`, so forward and local right are transformed consistently for
both sides.

Two deliberately separate directional models are provided:

- Movement uses an asymmetric elliptical velocity envelope: fastest forward,
  slower laterally, and slowest backward.
- Passing and attacking use independently tunable piecewise angular reach
  profiles: full court reach in the forward cone, smooth degradation to lateral
  reach, then smooth degradation to shorter backward reach.

All court, movement, interpolation, pass, attack, and overreach settings are in
`volleyball_rl/params.py`. Generate diagnostics and run the geometry-only
rollout with:

```bash
python scripts/visualize_directional_envelopes.py
python scripts/test_environment_rollout.py
pytest
```

Pass `--show` to the visualization script to open the figures when a graphical
display is available. Figures are always saved under `outputs/debug/` by
default.

## Deterministic rally simulator

The environment supports fixed-step tactical rallies initialized by a seeded
2 m/s neutral ball from court center toward either team's back third, plus
controlled passes/sets, attacks, straight-line ball flights, deterministic
player contact selection, three-contact enforcement, net crossing, in/out and
landing outcomes, and a structured event log. It deliberately does not model
vertical ball physics, jumping, or rotation.

Run a headless rally rollout and the stress test with:

```bash
python scripts/test_environment_rollout.py
python scripts/stress_test_rallies.py --rallies 10000
```

Simulation timing, ball speeds, target noise, contact radius, consecutive
contact behavior, reset formations, and reset jitter are configured in
`volleyball_rl/params.py`.

The tactical simulation now advances once per 0.5-second team decision. A ball
contact requires a player to be within 0.30 m of its realized endpoint, and the
third consecutive team contact is enforced as an attack in the simulator.

For every legal incoming flight, the paired PPO interface locks the closest
eligible player as a designated receiver. That player's low-level movement is
directed toward the realized endpoint using the normal directional speed and
court constraints; PPO movement remains authoritative for the other two
players. The assignment changes only when a new flight begins, excludes an
ineligible consecutive toucher, and is exposed as a three-value one-hot feature
in the existing observation slots. Receiving-side detection uses the endpoint
before the net-crossing update, so either physical team can move and contact a
fast ball during the same 0.5-second step.

## Recurrent historical self-play

The default training path continuously optimizes one main PPO-LSTM policy. Its
opponent is an episode-frozen latest snapshot, older snapshot, current-policy
copy, or freshly initialized policy. The main policy is never periodically
reset, and only its transitions enter the PPO optimizer. The learner is placed
on a random physical court side at each rally; existing canonical team-local
observations and actions make the weights symmetric across Team A and Team B.

The actor and critic have separate feature encoders and separate LSTMs. Both
the tactical simulator and Gym policy update every `0.5` seconds. Consequently,
the configured 10-second history and each truncated-backpropagation chunk
contain 20 PPO transitions. Runtime
hidden state continues across chunks and rollouts and resets only for an
environment whose rally ended.

Run a default training job with:

```bash
python scripts/train_self_play_ppo.py \
  --run-name volleyball_self_play \
  --seed 0
```

For a short validation run, use a smaller rollout and ten epochs:

```bash
python scripts/train_self_play_ppo.py \
  --run-name recurrent_smoke \
  --seed 0 \
  --epochs 10 \
  --n-envs 1 \
  --n-steps 64 \
  --batch-size 64 \
  --ppo-epochs 1 \
  --lstm-hidden-size 32 \
  --snapshot-interval 5 \
  --evaluation-interval 10 \
  --trajectory-interval 10 \
  --device cpu
```

Checkpoints, pool metadata, TensorBoard logs, episode/epoch CSV files,
fixed-seed self-play evaluations, and trajectory images are written below
`training_runs/<run_name>/seed_<seed>/`. Trajectories are generated at epoch 0,
every ten epochs by default, and at the final epoch. They show the complete ball
trace plus labeled tracks and final positions for all six players. Evaluate two recurrent
checkpoints with balanced court-side and initial-receiver swaps using:

```bash
python scripts/evaluate_self_play.py \
  --main training_runs/volleyball_self_play/seed_000/final_main.zip \
  --opponent training_runs/volleyball_self_play/seed_000/opponent_pool/snapshot_epoch_0020.zip \
  --rallies 64
```

`--no-lstm` retains a feed-forward PPO mode and `--no-self-play` trains the one
main policy against the run's fixed initial neural baseline. The older paired
PPO scripts remain available for reproducing previous experiments, but they are
not the default architecture.

## DO STUDIES COMMAND

conda activate volleyball_rl

python -m volley_cinema.main \
  --optim \
  --seed 42 \
  --epoch 5 \
  --team-a small normal tall \
  --team-b tall normal small