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
matched on every tick. This checks the client physics. On a live server,
collision order at wall corners can still change a landing.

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
aim, jump timing, sprint and release. Candidates covered gaps of 0-5
blocks, height changes of -3 to +1, lateral offsets of 0-2 and square
landings 1-3 blocks wide.

The fraction of strategies that land determines difficulty. The generator
uses the 194 of 243 types with a successful strategy, grouped into
[six levels](../configs/jump_levels.json). A flat gap to a 1×1 landing
ranges from 47% success at one block (level 0) to 1% at four (level 5).
A failed search from rest leaves open what a run-up or chained jump can do.

## 5. Courses and curriculum

[Course generation](../parkour/courses.py) targets 5-12 training jumps
or 10 evaluation jumps. It can stop early if placement fails. Training
requires at least two jumps. Each placement attempt samples an easier
level with probability 0.5 when available. Turns have probability 0.25
until 15 failed attempts force a turn. Initial yaw varies by up to 60°. New jumps must clear existing platforms,
but later platforms can obstruct earlier jumps.

The default pool holds 8,192 courses and replaces one eighth every 20
updates. The adaptive curriculum gives unlocked levels weight 1 and the
next level weight 3. That level unlocks at 60% success across at least
2,000 recent episodes.

[Training](../parkour/train.py) uses seed family 0 and excludes held-out
courses by hash. Validation families 2 and 5 select checkpoints. Test
families 1 and 4 measure standard and obstacle performance respectively,
using deterministic actions on 200 courses per level. The standard test
set has 1,200 courses, including 49 shorter than ten jumps.

## 6. PPO training

The actor and critic use separate 512-256-128 ELU networks and standardised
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
tick and sets yaw and controls for the next. Operator commands build
courses and teleport the bot at reset. [The offline bot](../bridge/offline_bot.js)
runs the same loop on prismarine-physics without a server.

`parkour.live` compares outcomes on the same courses and replays recorded
actions tick by tick in the simulator. [Bridge parity tests](../tests/test_bridge_parity.py)
check the JavaScript and Python observations to float32 precision.

## 8. Optional features

- [Course extensions and planning](abilities_plan.md) cover new block
  physics, jump types and a seeded search over action sequences. The
  live bot pauses during search and checks each plan in a copy of its world.
- [Skill distillation](combine_policies.md) trains one network on several
  groups of courses using the standard observation.
- [Held-out fingerprints](../tests/test_heldout_fingerprints.py) detect
  changes to evaluation courses.
