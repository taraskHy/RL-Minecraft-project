# Routing from local blocks and a goal

The router picks the next platform. The frozen [jump policy](../results/final_policy.pt)
handles movement. On 2,400 held-out courses in the simulator, the
[learned router](../results/routing/README.md) completed 96.42%, compared
with 91.42% for the greedy planner and 96.83% with the course list. It failed
58% fewer courses than the greedy planner, 86 instead of 206.

## 1. Perception

[The planner](../parkour/planner.py) scans a 25 × 25 window from 10 blocks
below the feet to 4 above. It groups adjacent blocks of equal height into
platforms. Each block needs air below and two clear blocks above. The planner
clips platforms to the window and excludes overhead beams.

[The router](../parkour/route_env.py) uses the same geometry, jump limits
and visited platforms. It allows height changes from -3 to +1 blocks and
gaps up to `MAX_GAP[dy] + 0.5`. The default straight-path check excludes
jumps around walls. [Neo routing](../results/neo_routing/README.md) handles
those jumps separately.

## 2. Greedy baseline

The greedy planner minimizes `horizontal gap - 2 × cos(angle to goal)` over
eligible platforms. [Validation trials](../results/planner/validation_tuning.jsonl)
compared distance, difficulty, drop penalties, critic scores and lookahead.
Lookahead gained as many standard courses as it lost on obstacles.

The [direct movement model](../results/runs/noroute-v2/config.json) hides
platform slots and progress and adds a wider block scan and landing history.
In [simulator tests](../results/README.md), it completed 85.4% of standard
courses and 70.9% of obstacle courses.

## 3. Route decisions

At the start and after landing on a new platform, the router fills the
jumper's four platform slots with the current platform and up to three
targets. The jumper sees progress as `1 - distance to goal / starting distance`.
The environment still tracks the actual course for scoring and termination.

Each visible platform has 45 features covering geometry, goal direction,
greedy rank, possible next jumps, route history and player state. Tokens
follow geometric order. The [network](../parkour/route_policy.py) uses two
transformer layers, width 128 and four attention heads. The actor scores
eligible platforms. The critic pools a separate set of encodings.

## 4. Training

[Route PPO](../parkour/route_train.py) uses family 0, levels 0-5, 5-12 jumps
and a 30% obstacle probability per jump. Training excludes held-out course
hashes. One transition spans the ticks between route decisions. Rewards
exclude the environment's time cost, use a 0.997 discount per tick and
subtract 5 for a stall or timeout. GAE uses λ = 0.95 per decision.

PPO trains the first target. The exported router also fills the next two
slots by argmax. All three use an imitation loss during training. The label
is the first selectable platform ahead in course order. Inference uses
only local observations and the goal.

## 5. Failure labels

- **Wrong platform** records a departure from course order. A shortcut can
  succeed, so this label alone does not establish why a course failed.
- **Nothing in view** means the router found no eligible target. A beam can
  hide a valid platform four blocks above it.
- **Jump** means the route followed the course but the bot fell, stalled or
  timed out. Landing on an obstacle counts as a fall.

## 6. Setup

Follow the [project setup](../README.md) and activate the virtual environment.
On Windows, use a short path outside OneDrive, Python 3.12 and a CUDA 12.8
driver for GPU training. Allow about 7 GB for setup. Check the device with
`python -c "import torch; print(torch.cuda.is_available())"`.

On the training PC, `python scripts/gpu_watchdog.py --hot 65 --cool 58 --every 1`
pauses GPU jobs above 65 °C and resumes them below 58 °C. If the watchdog
exits while jobs are suspended, use `python scripts/gpu_watchdog.py --resume-all`.

## 7. Checks

`python -m pytest tests/test_route.py tests/test_route_neo.py -q` compares
the router with the planner and the [JavaScript bot](../bridge/router.js)
with the simulator. Node and the bridge packages are needed for bot checks.
Compare routers on the same device. Set `CUDA_VISIBLE_DEVICES=-1` for CPU
runs. Pass JSON arguments directly to Python to avoid `run.cmd` splitting them.

## 8. Evaluation

[Route evaluation](../parkour/route_eval.py) plays one episode per course
using argmax, zero settling ticks, a 200-tick stall limit and a 4,000-tick
episode limit. Levels 0-5 have up to 10 jumps. Obstacle sets use a 50%
probability per jump.

| Split | Standard family | Obstacle family | Courses per level per family |
| --- | --- | --- | --- |
| Validation for checkpoint selection | 2 | 5 | 300 |
| Test once per frozen version | 1 | 4 | 200 |

The bots use the `local` fall rule. An episode ends if the player's feet
drop more than one block below the lowest platform top from the previous
checkpoint through the next two. The secondary `remaining` rule allows
longer drops onto later platforms. The [results and commands](../results/routing/README.md)
include paired comparisons and offline and live checks on the first ten
test courses per level. Report later versions separately.
