# Minecraft parkour with PPO

## 1. Task

The bot starts on platform 0 and must land on the last platform of an
unseen Minecraft Java 1.21.4 course. It may skip platforms. Training uses
a batched simulator. The same network controls a Mineflayer bot offline
and on a server.

## 2. Physics and parity

Mineflayer 4.39.0 computes movement client-side with prismarine-physics
1.11.1 every 50 ms. [The PyTorch port](../parkour/physics.py) preserves
operand order and uses float64 for movement and collisions. Both the port
and [the bot](../bridge/physics_patch.js) apply vanilla's `1e-7` collision
tolerance to prevent rounding errors from moving players into blocks.

[Parity tests against the patched library](../results/physics_parity.json)
covered 24,000 CPU and 75,000 GPU ticks on random block fields. The largest
position error was about 1.4e-14 blocks. Ground, collision and jump cooldown flags
matched on every tick. The client resolves horizontal collisions along x
then z. The server resolves the larger component first. At [wall corners](../results/corner_scan.json),
a difference over 0.25 blocks can trigger a server correction. The planner's
`--corner-limit` checks velocity, whereas the server checks displacement.

The server and client use different IDs for the sprint modifier. Applying
both would multiply walking speed by 1.3 twice. In minecraft-data 3.117.0
the server attribute maps to `generic.step_height`, so only the client's
1.3 multiplier applies. The bot also removes any movement speed attribute
each tick as a safeguard.

## 3. State, actions and reward

Each tick, [the environment](../parkour/env.py) takes one action. Five
independent heads yield 252 combinations.

| Head | Choices |
| --- | --- |
| Movement | Back, neutral, forward |
| Strafe | Left, neutral, right |
| Jump and sprint | On or off independently |
| Yaw change | 0, ±1.5, ±6 or ±20 degrees |

The standard observation has 255 values, with horizontal coordinates
relative to the player.

| Values | Features |
| ---: | --- |
| 6 | Velocity, ground contact, jump cooldown and horizontal collision |
| 5 | Previous action |
| 44 | Corners, relative height, validity and goal flags for the last platform reached and the next three |
| 196 | Floor height and ceiling flag at 98 points, from 1 block behind to 5.5 ahead and 1.5 to either side |
| 4 | Goal position and fraction of platforms reached |

Each tick rewards the decrease in remaining path length, plus 1 per
platform advanced and 10 for reaching the goal. It costs 0.01 per tick
and 5 for falling. Path length includes the distance to the next platform
centre and the chain of centre distances to the goal.

Goal and fall end the episode. By default, a fall means standing on an
obstacle or dropping more than one block below all platform tops from
`k-1` to `k+2`, where `k` is the last index reached. After 200 ticks
without advancing to a new platform or 3,000 training ticks in total,
PPO bootstraps from the final observation. A positive `--reward-stall`
makes a stall a terminal failure.

## 4. Jump feasibility

[The simulator study](../configs/jump_feasibility.json) tested 4,032
scripted strategies per jump from a 1×1 block. Strategies varied start,
aim, jump timing, sprint and release. Candidates covered gaps of 0–5
blocks, height changes of −3 to +1, lateral offsets of 0–2 and square
landings 1–3 blocks wide.

The fraction of strategies that land determines difficulty. The generator
uses the 194 of 243 types with a successful strategy, grouped into
[six levels](../configs/jump_levels.json). A flat gap to a 1×1 landing
ranges from 47% success at one block (level 0) to 1% at four (level 5).
A failed search from rest leaves open what a run-up or chained jump can do.

## 5. Courses and curriculum

[Course generation](../parkour/courses.py) targets 5–12 training jumps
or 10 evaluation jumps. It can stop early if placement fails. Training
requires at least two jumps. Each placement attempt samples an easier
level with probability 0.5 when available. Turns have probability 0.25
until 15 failed attempts force a turn. Initial yaw varies by up to 60°. New jumps must clear existing platforms,
but later platforms can obstruct earlier jumps.

The default pool holds 8,192 courses and replaces one eighth every 20
updates. The adaptive curriculum gives unlocked levels weight 1 and the
next level weight 3. That level unlocks at 60% success across at least
2,000 recent episodes.

### Evaluation protocol

Course families fix layouts independently of the training seed.
[Training](../parkour/train.py) uses family 0 and excludes held-out courses
by hash. Family 3 is for stress tests. Validation selects the checkpoint.
The original runs also logged test scores during training. With
`--test-once`, only the validation winner plays the test sets at the end.

| Course set | Validation family | Test family | Metric or selection rule |
| --- | --- | --- | --- |
| Standard, obstacles | 2, 5 | 1, 4 | Goal completion with deterministic actions on 200 test courses per level. Of 1,200 standard courses, 49 have fewer than ten jumps. |
| Ice | 17 | 16 | Basic courses with a 30% chance of ice per platform after the start. |
| Level 5 follow-up | 46, 47 | None | Mean across seeds on 2,000 courses per family, with and without obstacles respectively. |
| Single neo (wall jump) | 40 | 41, 49–51, 54 | Most strict completions, with ties going to the earlier checkpoint. Target 272/320. |
| Two neos | 52 | 53 | Most strict completions among checkpoints scoring at least 280/320 on family 40. |
| [Slime, posts](../results/neo/slime_choice.json) | 55, 57 | 56, 58 | Pick each winner separately from the same 92 checkpoints. Slime targeted 288/320 and stopped after a gain of two courses, below the five-course threshold. |
| [Water](../results/neo/water_choice.json) | 100 | 101 | Best of 16 checkpoints on 288 courses. Target 260 completions or ten below the planner, whichever is lower. |

**Level 5.** We defined [families 46 and 47](../results/level5_closer_look.json)
after two fine-tunes, before scoring either on those families. The
[three control runs](../results/level5_control.json) kept obstacle probability
0.3 and the adaptive curriculum. Raising the probability to 0.5 and giving
level 5 triple weight beat the control by 3.68 percentage points on family
46, above the two-point threshold. Test scores leave open whether both
changes were necessary.

**Neos.** Each single-neo set covers 32 layouts at ten jump positions.
Strict scoring requires touching each takeoff and target in order. The
player may step back after touching the takeoff and skip ordinary platforms.
Requiring every platform would reduce the planner's family 41 score from
276 to 271. Two separate neos differ from one jump around a longer wall.

The [planner](../parkour/neo_assist.py) searched all jumps with one retry,
14 braking ticks, a 48-tick retry horizon and up to three restarts.
The [specialist](../parkour/neo_skill.py) trained with PPO on arrival states
from families 60–69 (one neo) and 70–79 (two), with planner labels for DAgger.
Version d4 led 82 candidates on family 40 (289/320). It finished 265/320
(82.8%) on its [fresh test](../results/neo/skill_test.jsonl), family 51.
Its pooled 86.25% also includes families 41, 49 and 50, used for earlier
versions.

**Combined policy and gate.** Average the [four validation rates](combine_policies.md)
equally across basic, ice, advanced and extra courses. Replace an expert
only if the candidate improves that slot's validation score. Keep the
fine-tuned gate if its mean matches or exceeds the previous gate's.

## 6. PPO training

The actor and critic use separate 512–256–128 ELU networks and standardised
observations. The default update samples 16,384 environments for 32 ticks
(524,288 samples), then runs four epochs of eight minibatches. PPO uses
clip 0.2, entropy coefficient 0.005 and GAE λ = 0.95. The default discount
is 0.99. [The final policy](../results/runs/obstacles-g995/config.json)
uses 0.995.

[Early runs](../results/figures/training__v1_unstable_main-s0.png) suffered
large policy updates on rare actions with negative advantages. The trainer
clamps log ratios to ±20, applies dual clipping at 3A for negative advantage
A and stops an update if minibatch KL exceeds 0.05. The learning rate
starts at 3e-4 and adapts between 1e-5 and 1e-3 to target KL 0.01.

## 7. Bot evaluation

[The live bot](../bridge/parkour_bot.js) reads the world after each physics
tick, sets yaw directly and chooses controls for the next tick. Operator commands build
courses and teleport the bot to fractional coordinates at reset.
The builder rejects unsupported blocks. Use the course list for shaped
platforms because the router cannot detect them. [The offline bot](../bridge/offline_bot.js)
runs the same loop on prismarine-physics without a server.

`parkour.live` compares outcomes on the same courses and replays recorded
actions tick by tick in the simulator. To match the bot's start in
`parkour.neo_assist`, use `--settle 10`. Add `--plan-start 1` to search
before the first action. Check the first 64 specialist courses offline
before repeating them on the server.

## 8. Extensions and checks

- [Course extensions and planning](abilities_plan.md) cover new block
  physics, jump types and a seeded search over action sequences. The
  live bot pauses during search and checks each plan in a copy of its world.
- [Skill distillation](combine_policies.md) trains one network on several
  groups of courses using the standard observation.

### Compatibility checks

Keep experiment settings behind flags to preserve the PPO defaults,
course order and seed families. [Course fingerprints](../tests/test_heldout_fingerprints.py)
detect changes to the evaluation sets. Regenerate jump tables with
`python -m parkour.feasibility` and verify collision boxes with
`node bridge/export_shapes.js --check` from the repository root.

Keep the bridge lockfile and repeat offline and live comparisons after
dependency changes. Exclude [starts inside solid blocks](../tests/test_inside_block.py)
from physics comparisons. The [bridge tests](../tests/test_bridge_parity.py)
check Python and JavaScript observations to float32 precision. Preserve
the 255 standard or 355 water inputs, normalisation, `parkour-policy-v1`
export, rewards and stall and fall rules. The [planner tests](../tests/test_planner.py)
compare perceived platforms and route choices across both languages.
