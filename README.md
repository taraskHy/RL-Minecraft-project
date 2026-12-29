# Minecraft parkour with reinforcement learning

A bot that learns to run **parkour courses it has never seen** in Minecraft
Java 1.21.4, and reach the goal.

The agent is trained with PPO in a GPU simulator that reproduces Mineflayer's
own physics engine to about 1e-14 blocks, on endlessly generated courses of
increasing difficulty. The trained network then drives a Mineflayer bot on a
real Minecraft server, on new courses.

> The earlier course project (wood and stone tools in Survival) is archived
> on the `archive/survival` tag and the `codex/*` branches.

**Status:** see [TEAM_STATUS.md](TEAM_STATUS.md) (updated by hand, so it can lag behind [results/README.md](results/README.md), which is generated from the run files).
**Design and method:** [docs/design.md](docs/design.md).
**For AI agents and new contributors:** [AGENTS.md](AGENTS.md) (rules) and [HANDOFF.md](HANDOFF.md) (current state, what is left, what not to touch, open problems; kept up to date every session).
**Routing by RL (the teammate's PC, done):** a learned router beats the greedy route planner ([results/routing/README.md](results/routing/README.md); the brief was [docs/MISSION_ROUTING.md](docs/MISSION_ROUTING.md)); with the neo planner it also routes courses with a neo ([results/neo_routing/README.md](results/neo_routing/README.md)).
**The course report:** [docs/report_draft.md](docs/report_draft.md), exported in the submission format as `results/report_draft.pdf`.
**Results page:** `results/showcase.html` (open it in a browser).

**Where to look first (course code requirements):**

| Requirement | Where it is met |
| --- | --- |
| Clean, organized, commented RL agent code | The agent is the `parkour/` package: [environment and reward](parkour/env.py), [actor-critic network](parkour/model.py), [PPO training](parkour/train.py), [course generator](parkour/courses.py). Every module opens with a docstring that explains its part; the map is in [How it works](#how-it-works). |
| Reproducibility | [Reproduce the results](#reproduce-the-results): exact commands, seeds and the files each number comes from; the trained weights are in Git (`results/final_policy.pt`); `tests/` checks the simulator against the real physics library. |
| Version control | This Git repository: one commit per result with the evidence under `results/`, work on branches merged by pull request ([Version control](#version-control)). |

## Results so far

Final policy: `obstacles-g995` (discount 0.995), chosen on the validation courses.

| What | Result | Where measured |
| --- | --- | --- |
| Unseen courses of up to 10 jumps, all 6 levels (1,200) | 98.4% (hardest level 93.5%) | simulator |
| Unseen courses with obstacles (1,200) | 95.2% (hardest level 81.0%) | simulator |
| All 194 jump types of levels 0-5 from a standing start (wide and neo jumps not part of this test) | all made (hardest level 99.1%) | simulator |
| The bot's JavaScript on Mineflayer's physics engine | 59/60 standard, 57/60 obstacle, 3/4 hand-designed; identical to the simulator | prismarine-physics, no server |
| Physics port against the real library | 1.4e-14 blocks over 99,000 ticks (`results/physics_parity.json`) | Node + prismarine-physics |
| **Real Minecraft 1.21.4 server** | **59/60 standard, 57/60 obstacle, 3/4 hand-designed; identical to the simulator, 0 server corrections** | real game, Mineflayer bot |
| Route planner instead of the course list (only the goal position given) | 92.3% standard, 90.5% obstacle (1,200 each); 51/60 and 56/60 in real Minecraft (validation-retuned planner, now default), identical to the simulator | simulator; real game |
| Learned router instead of the course list (PPO, the teammate's PC; the final policy jumps) | 97.8% standard, 95.0% obstacle (1,200 each, test played once); 57/60 and 56/60 in real Minecraft, identical to the simulator, 0 server corrections | simulator; real game |
| Neo jumps learned from demonstrations (a separate neo policy) | 29.0% of 210 held-out level 6-8 courses with a neo (0% before); 11/31 neo courses in real Minecraft, identical to the simulator | simulator; real game |
| Courses with exactly one neo, final policy plus a neo planner that searches each takeoff (320 test courses, played once) | 86.25% (276) with the course list; without it, with the learned router, 78.75% (252), then 87.5% (280) in an additional test when the jumps leading to a wall are planned too; best policy alone 42.8%. On the first 64 in real Minecraft: 55, 52 and 59, identical to the simulator, 0 server corrections | simulator; real game |
| The same one-neo courses with no search: the final policy plus a learned neo skill (PPO on the neo's block alone, from the final policy's own arrival states, then DAgger rounds from the planner), handed each neo by the neo detector or by the learned router (version d4, now `results/neo_skill_v3.pt`; the two-neo version below replaced it) | 86.25% of 1,280 test courses over four test sets (the router as the switch: 84.1%), against the planner's 88.4%; a single 320-course set varies by about 4 points (the shipped version's own fresh set: 82.8%; the version before it, 86.6% on its own). The first version made 82.5% on the original test set. On the first 64 test courses: 55/64 offline and in real Minecraft, identical to the simulator | simulator; real game |
| Courses with two neos (back to back, one or two jumps apart; 320 test courses, played once): the neo skill trained on two-neo blocks too | 236 (73.75%) with the course list, 240 (75.0%) with the learned router as the switch, against the final policy plus neo planner's 245 (76.6%); the skill before this training: 208 of 320 on validation, against the planner's 246; one neo, fresh test set: 86.9%. On the first 64 test courses: 48 and 50, offline and in real Minecraft, identical to the simulator, 0 server corrections | simulator; real game |
| Course builder (kept on the training PC only, not in this repository): build a course in Minecraft yourself with the modelled blocks; the bot scans it (refusing and naming any block it cannot model) and plays it, by the learned router or the course list | demo courses scanned back exactly; in real Minecraft the same outcome and ticks as the simulator (largest replay difference 1.6e-13 blocks) | real game |
| One network for every skill (PPO plus distillation from the specialists) | 86.4% mean over four skill groups on test, a match for the best specialist of each group; 59/60 and 59/60 on the final policy's bot courses in real Minecraft | simulator; real game |

The one hand-designed course the final policy misses is the neo course. Neo jumps are not in
its training. The neo policy (`runs/neo-dagger3`) does not finish it either: it passes the first
neo (from a 2x2 block) and falls at the second, after 3 of 11 jumps, in the simulator, offline
and in real Minecraft (`runs/neo-offline-final`, `runs/neo-live-final`).

Details, figures, the reward ablation and the other experiments:
[results/README.md](results/README.md). 3D replays of the first final policy's real-game runs (`runs/live2-*`): open
`results/replay_viewer.html` in a browser. Ghost races of ten training stages of a separate
short run (`runs/progress-demo`, 400 iterations, not a final policy) on the same unseen course:
`results/theatre.html` (Overview camera), rendered to 1080p MP4 in `results/videos/` by
`scripts/render_videos.py`. The first-person showcase videos and the planner videos there were
made with the first final policy; `real_minecraft_neo_level7.mp4` and
`replay_137_neo_policy_level_7_course_5.mp4` show the neo policy, and
`replay_295_learned_no_course_list_level_5_course_1.mp4` the learned no-route model.
Final policy in Git: `results/final_policy.pt` (weights, for `run.cmd offline` /
`run.cmd live --checkpoint`) and
`results/final_policy.json` (the exported network the bot loads). The first final policy
(`obstacles-ft`, discount 0.99) is `results/final_policy_v1.pt` and `.json`.

## How it works

```text
parkour/physics.py      batched port of prismarine-physics (the engine Mineflayer moves bots with)
parkour/courses.py      procedural courses: chains of platforms with gaps, height changes, turns
parkour/feasibility.py  which jumps are possible, and how forgiving each one is -> 6 difficulty levels
parkour/env.py          batched GPU environment: observation, reward, termination, curriculum
parkour/model.py        actor-critic network, exported to JSON for the bot
parkour/train.py        PPO training and held-out evaluation
parkour/planner.py      greedy route planner: finds the next platforms from the blocks around the bot
parkour/route_*.py      the learned router (a second PPO agent that picks the next platform)
parkour/live.py         run a policy in real Minecraft (or offline on Mineflayer's physics) and compare
parkour/server.py       local void-world Minecraft server
parkour/mc_replay.py    play saved recordings back in real Minecraft (bridge/replay_bot.js)
bridge/policy.js        the bot's observation, rules and network (mirrors the Python code)
bridge/parkour_bot.js   the live Mineflayer bot
bridge/offline_bot.js   the same bot loop on prismarine-physics without a server
tests/                  physics parity with the real engine, JS/Python parity, env and course checks
scripts/                one-off studies, page and video builders; reproduce_final_policy.py re-checks the headline numbers
configs/                jump difficulty levels and course settings written by the feasibility study
results/                shipped policies, archived run logs and every reported table (results/README.md)
```

## Quick start (Windows)

```bat
setup.cmd                 :: Python packages, portable Node/Java, the Minecraft 1.21.4 server jar
run.cmd test              :: all checks, including physics parity against the real engine
run.cmd train --run my-first-run --iterations 300
```

A 300-iteration run (157 million game ticks) takes 10 to 18 minutes on an RTX
5080 (15.6 for `runs/main-s0`) and already solves most easy and medium unseen
courses. Results go to `runs/my-first-run/` (`train_log.csv`, `eval_log.csv`,
checkpoints and the exported `policy_best.json`).

Play held-out courses with the trained policy:

```bat
run.cmd offline --checkpoint runs\my-first-run\checkpoints\best.pt --out runs\offline-check
run.cmd accept-eula --agree    :: once per PC, only if you accept https://aka.ms/MinecraftEULA
run.cmd live --checkpoint runs\my-first-run\checkpoints\best.pt --out runs\live-check --viewer YourMinecraftName
```

With `--viewer`, join `127.0.0.1:25570` in Minecraft Java 1.21.4. The bot puts
you in spectator mode, and from the second course on your camera follows it.

### Watch the saved replays in real Minecraft

Every recorded run under `results/games/` (and any new one under `runs/`) can be
played back in the real game, for a demo or to film it:

```bat
run.cmd replay results\games\v2-live-showcase --viewer YourMinecraftName
run.cmd replay results\games\v2-live --courses "0,12,40" --camera follow --speed 0.5
```

The local server starts, you join `127.0.0.1:25570` with Minecraft Java 1.21.4
and are put in spectator mode, and the bot builds each recorded course and
retraces the recorded run tick by tick (the outcome is the recorded one; nothing
is re-simulated). By default the camera chases the bot, and an overlay shows
what the networks did: at each decision of the learned router, a label over
every platform it could choose with the probability it gave it (rebuilt from
the recorded states by `bridge/router_trace.js`, and shown only where that
reproduces the run's own recorded plans), the network acting on each tick (the
final policy or a skill) and the keys it pressed, and a bar with the platforms
reached. Options: `--camera chase|overview|follow|free` (behind the bot,
beside the course, the bot's own eyes, or wherever you fly), `--no-overlay`, `--style grass|stone|rainbow`,
`--only success|fail`, `--limit N`, `--speed` (0.5 is half speed), `--loop`,
`--no-titles`. Record the screen with OBS or the Xbox Game Bar (Win+Alt+R); F1
hides Minecraft's interface. `results/real_replays.html` lists the recordings
of each set, and the folder names there are the ones to pass.

To film without being there, keep Minecraft open (joined, visible, not
minimized) and run:

```bat
run.cmd replay showcase --viewer YourMinecraftName --record runs\real-minecraft-videos
```

`hard` plays every completed one-neo, two-neo and level 4-5 standard course of
the learned router's runs, and every completed ice and shaped-block course
(169, about 50 minutes), the same way. `showcase` is a fixed mix from the archive (`parkour/mc_replay.py`
`SHOWCASE`, 27 completed courses: hand-designed, standard, obstacles, one and
two neos, slime, water, ice, shaped blocks, ladders), and `--record` saves each
course as its own video (`01_hand-designed-tour.mp4`, ...) with ffmpeg's capture
of the Minecraft window (Windows; ffmpeg from `imageio-ffmpeg` or the PATH).
Set Minecraft's Video Settings > Inactivity FPS Limit to "Minimized" first:
with "AFK" the game drops to 10 fps after 10 minutes without input.

To choose what to film, photograph the courses first:

```bat
run.cmd replay gallery --viewer YourMinecraftName --photos runs\course-gallery
```

`gallery` is every completed course of the sets above plus slime, water,
ladders, hard obstacles and the hand-designed ones (301). Each is built and
photographed from three angles with the recorded path drawn in red, and
`runs\course-gallery\index.html` shows them all with filters and a pick box.
Its "Download picks.txt" gives a list that `run.cmd replay picks.txt ...`
plays (and `--record` films) exactly.

## Quick start (Linux or macOS, CPU only)

Without an NVIDIA GPU, the tests and every evaluation of the checkpoints in
`results/` still run on the CPU; training is practical only on a GPU.
Python 3.12 or newer and Node.js 22 are needed.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # torch 2.11.0 from PyPI runs on the CPU too
# The JavaScript bot and the physics parity tests need the bridge packages:
(cd bridge && CI=true npx -y pnpm@11.25.0 install --frozen-lockfile --ignore-scripts --store-dir ../.local/pnpm-store)
mkdir -p .local/runtime/node && ln -s "$(which node)" .local/runtime/node/node.exe   # the tests look for node.exe
.venv/bin/python -m pytest tests -q
```

The `run.cmd` commands map to plain modules: `run.cmd train ...` is
`python -m parkour.train ...`, `run.cmd offline ...` is
`python -m parkour.live --offline ...`, `run.cmd report` is
`python -m parkour.report` (that one needs the training PC's `runs/`).

## Reproduce the results

All randomness is seeded. Courses come from
`numpy.random.default_rng([2026, family, level])`: family 0 trains, 2
(standard) and 5 (obstacles) pick checkpoints, and 1 (standard) and 4
(obstacles) are the test sets, which are only reported, never used to choose
(`parkour/train.py`, `held_out_courses`). Training uses `--seed 0` unless a
flag says otherwise. Evaluation plays one episode per course with the most
likely action, so it gives the same result every time on the same device.

**1. Check the simulator and the bot** (about 25 minutes on a CPU):

```bash
python -m pytest tests -q        # physics parity with prismarine-physics, Python/JavaScript parity, courses, env
```

**2. The final policy's headline numbers from the weights in Git**
(simulator; the first two rows of the results table):

```bash
python scripts/reproduce_final_policy.py                 # 2 x 1,200 test courses; 13 min on a cloud CPU
python scripts/reproduce_final_policy.py --per-level 20  # a quick, noisier subset
```

It prints the success rate per level next to the reported 98.4% (standard)
and 95.2% (obstacles).

**3. Retrain the final policy** (GPU; 120 + 44 minutes on an RTX 5080). The
two runs behind `results/final_policy.pt`, with the settings stored in
`results/runs/main-g995/config.json` and `results/runs/obstacles-g995/config.json`:

```bash
python -m parkour.train --run main-g995 --gamma 0.995                       # 3,000 iterations, seed 0
python -m parkour.train --run obstacles-g995 --gamma 0.995 --iterations 1000 --obstacle-prob 0.3 \
    --init-from runs/main-g995/checkpoints/latest.pt                        # obstacle fine-tune
python scripts/reproduce_final_policy.py --checkpoint runs/obstacles-g995/checkpoints/best.pt
```

`best.pt` is the checkpoint with the highest validation score. Logs go to
`runs/NAME/` (`train_log.csv`, `eval_log.csv`, `eval_val_log.csv`,
`summary.json`); the archived logs of the original runs are in
`results/runs/NAME/`. GPU arithmetic is not bit-for-bit deterministic, so a
retrained policy matches the reported numbers within run-to-run variation
(the three seeds of the hyperparameter study are in
[results/README.md](results/README.md)), not exactly.

**4. The other rows of the results table:**

```bash
python -m parkour.jumpeval --checkpoint results/final_policy.pt --out jumps.json      # every jump type alone
python -m parkour.planner --checkpoint results/final_policy.pt --family 1             # route planner, standard test
python -m parkour.planner --checkpoint results/final_policy.pt --family 1 --obstacles # route planner, obstacle test
python -m parkour.live --offline --checkpoint results/final_policy.pt --per-level 10 --out runs/offline-check   # JavaScript bot, no server
python -m parkour.live --offline --obstacles --checkpoint results/final_policy.pt --per-level 10 --out runs/offline-obstacles
python -m parkour.live --checkpoint results/final_policy.pt --per-level 10 --out runs/live-check   # real Minecraft (Windows PC, EULA accepted)
```

Each result in [results/README.md](results/README.md) names the run or file it
comes from; `python -m parkour.report` regenerates that page from the run files
on the training PC.

## Version control

The project is developed in Git on GitHub. Each experiment or fix is one
commit that also adds its evidence (logs under `results/runs/`, summaries
under `results/`), so the history shows how every reported number was
produced. New work goes on a branch and is merged into `main` through a pull
request, with `pytest tests` passing. Trained weights that results are quoted
from are never overwritten: a new policy gets a new file and the old one is
kept (`final_policy_v1.pt`). [AGENTS.md](AGENTS.md) lists the rules every
contributor follows, and [HANDOFF.md](HANDOFF.md) keeps a dated session log.

### Local-only tools

The course builder (build a course by hand on the local Minecraft server and
let the bot play it) is kept on the training PC and is not part of this
repository: `parkour/builder.py`, `parkour/build_session.py`,
`bridge/builder_bot.js`, `bridge/builder_panel.js` and `tests/test_builder.py`
are listed in `.gitignore`. Nothing else imports them, and no reported number
depends on them. The Minecraft server jar and world are downloaded by
`setup.cmd` into `.local/` and were never committed. To get the builder back
on a PC from the last commit that had it:

```text
git checkout 223c224 -- parkour/builder.py parkour/build_session.py bridge/builder_bot.js bridge/builder_panel.js tests/test_builder.py
git reset -q -- parkour/builder.py parkour/build_session.py bridge/builder_bot.js bridge/builder_panel.js tests/test_builder.py
```

The second line keeps them untracked, so they stay local.

## Rules that keep the results honest

- Every reported number comes from files under `runs/` or `results/`, and
  says whether it is the simulator, the offline JavaScript bot, real
  Minecraft, or (for physics parity) the real physics library.
- Test courses come from a separate seed family and never appear in training.
- Course building and the start teleport use server commands (the
  environment's reset); during an episode the bot only uses movement
  controls.
