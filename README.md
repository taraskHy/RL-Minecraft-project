# Minecraft parkour with reinforcement learning

Can a bot trained in simulation finish unfamiliar courses in Minecraft Java 1.21.4?
A PPO policy trained on procedurally generated courses finished **98.4%** of
standard test courses in the simulator. In Minecraft it finished **59 of 60**,
matching the simulator on every course in that sample.

[Report](docs/report_draft.md) · [PDF](docs/report_draft.pdf) ·
[Design](docs/design.md) · [Results](results/README.md) ·
[Data and weights](results/DATA.md) · [Evaluation protocol](docs/design.md#evaluation-protocol)

## How it works

1. [Generate courses](parkour/courses.py) from jumps ranked by
   [difficulty](parkour/feasibility.py). The goal is to land on the last platform.
2. [Simulate movement](parkour/physics.py) at 20 ticks per second of game time,
   in parallel on a GPU. The [environment](parkour/env.py) rewards progress,
   new landings and completion, and penalizes falls and elapsed time.
3. [Train with PPO](parkour/train.py). The [actor](parkour/model.py) uses 255
   inputs and chooses movement, strafe, jump, sprint and turn each tick.
   A separate critic estimates returns.
4. Export the weights for the [JavaScript policy runner](bridge/policy.js). The
   [offline bot](bridge/offline_bot.js) uses prismarine-physics. The
   [live bot](bridge/parkour_bot.js) uses Mineflayer on a local server.
   Server commands build and reset courses. During play the bot uses movement controls.

## Why PPO?

A jump can fail if the bot takes off one tick too late. Proximal policy
optimization (PPO) lets us train on each batch several times. Its clipping
rule discourages large changes in the probability of jumping at a given
tick. We collect the fresh data PPO needs each iteration by running
[16,384 simulations in parallel](results/runs/main-g995/config.json).

## Results

The final checkpoint is `obstacles-g995` iteration 699, selected on validation.
Simulator columns cover 1,200 test courses each across levels 0–5. The two
Minecraft columns cover 60 courses each from the same sets.

| Route input | Simulator, standard | Simulator, obstacles | Minecraft, standard | Minecraft, obstacles |
| --- | ---: | ---: | ---: | ---: |
| Course list | 98.4% | 95.2% | 59/60 | 57/60 |
| [Greedy planner](parkour/planner.py) | 92.3% | 90.5% | 51/60 | 56/60 |
| [Learned router](results/routing/README.md) | 97.8% | 95.0% | 57/60 | 56/60 |

With the course list, both bots also finished 3 of 4 hand-designed courses.
The missed course requires jumps around walls (neos), absent from the final
policy's training. All 124 outcomes, including five failures, matched the
[simulator check](parkour/live.py) that waits ten idle ticks like the bot.
The full benchmark starts immediately. The server made no corrections.
The [physics comparison](results/physics_parity.json) measured a
maximum position error of 1.42 × 10⁻¹⁴ blocks over 99,000 ticks.

See the [experiments](results/README.md) for ablations, tuning and specialist
policies, and the [neo routing study](results/neo_routing/README.md) for
courses that require both routing and wall jumps.

## Setup

Run commands from the repository root. Training uses an NVIDIA GPU.
The simulator can evaluate the included weights on CPU.

### Windows

Install Python 3.12 with the `py` launcher. The setup script installs the
Python dependencies, portable Node.js, pnpm, Java and the Minecraft server.

```bat
setup.cmd
run.cmd test
.venv\Scripts\activate
```

### Linux or macOS

Use Python 3.12 and Node.js 22 or newer. The bridge tests look for
`node.exe` at the path below.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
(cd bridge && CI=true npx -y pnpm@11.25.0 install --frozen-lockfile --ignore-scripts --store-dir ../.local/pnpm-store)
mkdir -p .local/runtime/node
ln -s "$(command -v node)" .local/runtime/node/node.exe
python -m pytest tests -q
```

## Reproduce the results

With the environment active, evaluate the [shipped weights](results/final_policy.pt).
The first command runs the full 2,400-course simulator evaluation. Use
`--per-level 20` for a smaller sample.

```bash
python scripts/reproduce_final_policy.py
python -m parkour.jumpeval --checkpoint results/final_policy.pt --out jumps.json
python -m parkour.planner --checkpoint results/final_policy.pt --family 1
python -m parkour.planner --checkpoint results/final_policy.pt --family 1 --obstacles
```

For the [wall-jump specialist](results/DATA.md#reproduce-the-specialist-scores),
the fresh test yielded 265/320 (82.8%). Pooling that set with three used
for earlier versions gave 1,104/1,280 (86.25%).

Training uses family 0. Held-out courses use
`numpy.random.default_rng([2026, family, level])`. Families 2 and 5 select
checkpoints. Families 1 and 4 measure standard and obstacle test success. Evaluation takes the most likely action in each head, once per course.
Each test set has 200 courses per level and up to 10 jumps per course.

### Retrain on a GPU

Train for 3,000 iterations, then fine-tune for 1,000 with a 0.3 obstacle
probability per jump. Both runs use seed 0. The archived runs predate the
[change to environment sampling](parkour/env.py). Evaluation now uses a
separate random generator, so new training runs can produce different
weights even with the same seed. The [regression test](tests/test_training_lifecycle.py)
checks that changing the evaluation interval leaves CPU training unchanged.

```bash
python -m parkour.train --run main-g995 --gamma 0.995
python -m parkour.train --run obstacles-g995 --gamma 0.995 --iterations 1000 --obstacle-prob 0.3 --init-from runs/main-g995/checkpoints/latest.pt
python scripts/reproduce_final_policy.py --checkpoint runs/obstacles-g995/checkpoints/best.pt
```

Training writes logs and checkpoints to `runs/NAME/`. Compare with the archived
[base run](results/runs/main-g995/) and [fine-tune](results/runs/obstacles-g995/).
The bot runner exports the requested checkpoint to `policy.json` in the output
folder. See the [archived export](results/final_policy.json). The earlier policy
(discount 0.99) is preserved as `results/final_policy_v1.pt` and `.json`.

### Run the bot on Windows

```bat
python -m parkour.live --offline --checkpoint results\final_policy.pt --per-level 10 --out runs\offline-check
python -m parkour.live --offline --checkpoint results\final_policy.pt --per-level 10 --obstacles --out runs\offline-obstacles
```

Live play requires accepting the [Minecraft EULA](https://aka.ms/MinecraftEULA)
once per machine. Run the first command only if you agree. To spectate, replace
`YourMinecraftName` and join `127.0.0.1:25570` in Minecraft Java 1.21.4.

```bat
python -m parkour.server accept-eula --agree
python -m parkour.live --checkpoint results\final_policy.pt --per-level 10 --out runs\live-check --viewer YourMinecraftName
```

Add `--obstacles` and use a new output folder for the obstacle set. Use
`--courses-file configs\showcase_courses.json` for the four hand-designed
courses. For custom courses, see the [builder](parkour/builder.py).

## Project files

Open [the showcase](results/showcase.html) locally for videos and replays.
The 3D viewers load three.js from a CDN. The [videos](results/videos/) play offline.
Run `python -m parkour.result_tables` for individual training runs and bot scores.
See the [data index](results/DATA.md#training-operations) for training settings
and the [compatibility checks](docs/design.md#compatibility-checks) for tests.
The earlier survival project is archived under the Git tag `archive/survival`.
