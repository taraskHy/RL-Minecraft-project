# PPO for Minecraft Parkour on Unseen Courses

**Team:** Ethan Hyatt - 331250803, Noam Malka - 331184887, Itay Shoor - 216187922. Introduction to Reinforcement Learning, final project.

## Replays

[Open the replay page](https://claude.ai/artifact/KMCJ1SbmmufZBdCquGn93N) to watch
the videos and interactive 3D replays in the browser. These videos also download from the repository:

- [The final policy in Minecraft on three courses](https://github.com/taraskHy/RL-Minecraft-project/raw/main/results/videos/real_minecraft_showcase_final.mp4) (35 s)
- [The same courses with the learned router choosing the route](https://github.com/taraskHy/RL-Minecraft-project/raw/main/results/videos/real_minecraft_showcase_router.mp4) (35 s)
- [A jump around the end of a wall, a neo](https://github.com/taraskHy/RL-Minecraft-project/raw/main/results/videos/real_minecraft_neo_level7.mp4) (14 s)
- [A low ceiling, ice, slime and a ladder](https://github.com/taraskHy/RL-Minecraft-project/raw/main/results/videos/real_minecraft_new_skills_one_network.mp4) (58 s)
- [Ten stages of training on one course](https://github.com/taraskHy/RL-Minecraft-project/raw/main/results/videos/ghost_race_00_tour.mp4) (16 s)

## 1. Introduction

Can an agent learn to jump between platforms in simulation and finish
unfamiliar parkour courses in Minecraft?

We trained a policy with proximal policy optimization (PPO) on generated
courses. It completed **98.4% of 1,200 unseen standard courses** and
**95.2% of 1,200 obstacle courses** in simulation. On a local Minecraft
1.21.4 server, a Mineflayer bot completed 119 of 124 courses. All 124
outcomes matched simulation, including the five failures.

On 2,400 simulator courses, we kept the jumper fixed and replaced
greedy route selection with a learned router. The bot finished **120
more courses**, cutting failures from 206 to 86 **(58% fewer)**.

![Unfinished courses with greedy routing, learned routing and a supplied route](../results/figures/routing_failures.png)

*Figure 1. Failed courses by routing method. The supplied route gives
the bot the platform order in advance.*

## 2. Related work

MineRL (Guss et al., 2019) and VPT (Baker et al., 2022) use human data for
Minecraft tasks such as survival and crafting. We isolate movement and
generate our own training data. As in simulated locomotion and robot
parkour (Heess et al., 2017, Zhuang et al., 2023, Cheng et al., 2024),
varied terrain tests transfer. Here we can also compare movements against
the bot's physics engine tick by tick.

Procgen (Cobbe et al., 2020) showed how agents overfit small sets of levels.
We separate training and evaluation by seed family, use a difficulty
curriculum (Bengio et al., 2009) and reward progress along the course,
inspired by potential-based shaping (Ng et al., 1999).

## 3. Simulator and physics checks

Mineflayer computes movement on the client with prismarine-physics.
The server checks the position using Minecraft's collision order. In 40
recorded runs, corrections occurred only at wall corners where the two
positions differed by more than 0.25 blocks (section 7.8).

Our [PyTorch simulator](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/parkour/physics.py) preserves the operand order
of prismarine-physics 1.11.1 in float64. It models acceleration, sprint
boosts, drag, gravity, jump cooldown, collisions and step-up. The bot ignores
the server's extra sprint modifier to match vanilla sprint speed.
Levels 0-5 use air and full blocks. Optional extensions cover ice, shaped
blocks, slime, ladders and water.

We compared random actions on random block fields against the Node.js
library using the same 1e-7 collision tolerance. Across 99,000 ticks on CPU
and GPU, the largest position error was **1.4e-14 blocks**. Ground,
collision and cooldown flags always matched in the [parity tests](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/physics_parity.json).
Separate checks cover the extensions (`results/physics_parity_*.json` and
`tests/test_physics_parity.py`).

## 4. Courses and difficulty

The generator varies gap (0-5 air blocks), height change (-3 to +1), lateral
offset (0-2) and platform size (1×1, 2×2 or 3×3 blocks).

**Difficulty.** For each of 243 jump types, we tried 4,032 combinations of
start position, aim, jump timing, sprint and forward release from rest on
a 1×1 block. The fraction that landed defines *forgiveness*. For a 1×1
landing, flat gaps of 1, 3, 4 and 5 blocks scored 0.47, 0.08, 0.01 and 0.
The 194 types with a successful landing form six difficulty levels.

**Generation.** Each proposal has a 50% chance to use an easier level
when available. The default turn probability is 0.25. After 15 failed
attempts, the generator forces a turn. New jumps must clear existing
platforms, but later platforms can obstruct earlier paths. Training targets
5-12 jumps and tests target 10. Placement can stop early.

**Data splits.** Standard training uses seed family 0 and excludes held-out
courses. Standard and obstacle sets use validation families 2 and 5 (100
courses per level by default) and test families 1 and 4 (200 per level).
Obstacle tests use a probability of 0.5 per jump to try placing a low beam
or decoy pillar. Sections 7.7-7.9 use larger validation samples.

Other validation/test family pairs are ice 17/16, one wall jump 40/41,
two wall jumps 52/53, slime 55/56, posts 57/58 and water 100/101. Families
49-51 and 54 are fresh single-wall tests. Families 46 and 47 are validation
only, each with 2,000 level-5 courses, with and without obstacles respectively.

## 5. Problem formulation and training

**Objective.** Reach the last platform before falling or stalling. Training
maximises expected discounted return. Evaluation measures the fraction of
courses completed.

**State and reset.** The state includes the course, position, velocity,
yaw, ground and collision flags, jump cooldown, previous action, tick and
stall counters, and the furthest platform reached (*k*). The agent starts
at rest at the centre of platform 0, facing within 60° of platform 1.
The course fixes the starting angle. Counters and *k* start at zero.

**Observation.** The memoryless policy receives 255 values in the player's
frame. Later platforms beyond its view and the counters remain hidden, so
the process is partially observable. For example, the same view can
occur one tick or 100 ticks before the stall limit.

- Motion and contact state (6) and previous action (5).
- Platforms *k* through *k*+3, with validity, goal flag, corners and height (44).
- Floor height and ceiling flag at 98 points, from 1 block behind to 5.5
  ahead and 1.5 to either side (196).
- Goal offset (3) and fraction of platforms reached (1).

**Actions and dynamics.** Every 50 ms the agent selects a move (back, none,
forward), strafe (left, none, right), jump, sprint and yaw change (0°, ±1.5°,
±6° or ±20°). These five choices give 3 × 3 × 2 × 2 × 7 = 252 combinations.
The simulator applies yaw first, advances physics one tick and updates *k*.
Transitions are deterministic given the state and action. Training samples
courses at reset and actions at each tick.

**Reward.** The [environment](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/parkour/env.py#L721-L766) adds these terms each tick.
Remaining distance runs from the feet to the next platform's top centre,
then centre to centre along the route.

| Term | Contribution | Episode effect |
| --- | --- | --- |
| Progress | Decrease in remaining distance | Continue |
| Landing | +1 per unit increase in *k*, including skips | Continue |
| Time | -0.01 per tick | Continue |
| Goal | +10 on the final platform | Success |
| Fall | -5 below the fall limit or on an obstacle | Failure |
| Stall | 0 after 200 ticks without progress | Truncate and bootstrap |

The fall limit is one block below the lowest platform top from *k*-1 to
*k*+2. Stalling means no increase in *k*. On a 12-jump course, the stall
rule limits play to 2,400 ticks, below both the 3,000-tick training cap
and the 4,000-tick evaluation cap. Section 7.7 tests a terminal stall penalty.

**Why PPO?** A small change in jump timing can turn a landing into a fall.
We chose PPO (Schulman et al., 2017) because its clipped objective
discourages large changes in action probabilities as we train for several
epochs on each batch. Advantage actor-critic (A2C) typically updates once
per rollout. Our [PPO implementation](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/parkour/train.py#L760-L815)
uses up to four epochs, with early stopping when the policy changes too
much. Parallel simulation on the GPU makes fresh rollouts practical.

Continuous motion and varied layouts make a table of states impractical.
The [actor](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/parkour/model.py#L99-L131) represents 252 combinations with five action heads.
Given observation $o$, the joint probability is
$\pi(a\mid o)=\prod_{h=1}^{5}\pi_h(a_h\mid o)$.
We sum the heads' log probabilities before comparing policies.

**Policy update.** Let $r_t$ be the new probability of the sampled
action divided by its rollout probability. Given estimated advantage
$\hat A_t$, PPO averages the following term over the batch.

$$
L_t^{\text{clip}}=\min\left(r_t\hat A_t,\ \text{clip}(r_t,0.8,1.2)\hat A_t\right).
$$

For a jump with positive advantage, increasing its probability beyond
1.2 times the old value earns no further gain in this term. For
negative advantages, dual clipping bounds the term below by $3\hat A_t$.

Generalised advantage estimation (Schulman et al., 2016) helps credit
earlier actions, such as starting a sprint, for a later landing. We used
λ = 0.95 to balance bias and variance and raised the default discount
from 0.99 to 0.995 for the final policy.

Separate actor and critic networks use standardised observations and
512, 256 and 128 hidden units with ELU activations. Each update uses 16,384
environments × 32 ticks and four epochs of eight minibatches. PPO clipping
is 0.2 and the entropy coefficient is 0.005. The level-5 follow-up, fourth
DAgger round and section 7.10 used 8,192 environments × 64 ticks with 32
minibatches (eight for the gate).

**Episode boundaries.** At a goal or fall, future value is zero.
At a time limit or ordinary stall, training adds the discounted value
of the final observation before reset. This estimates the return if
play continued. Advantage estimates stop at the reset. Evaluation
counts every unfinished course as a failure.

**Reward shaping.** With remaining distance $D_t$, our progress reward
is $D_t-D_{t+1}$. Potential-based shaping with potential $-D_t$ would
give $D_t-\gamma D_{t+1}$ (Ng et al., 1999). With $\gamma=0.995$,
the expressions differ, so we evaluated shaping empirically. It cut
the time to 80% success from 140 to 50 million ticks, with similar
final scores (section 7.2).

**Curriculum.** Each unlocked level has weight 1. The next has weight 3
until success reaches 60% over at least 2,000 episodes. It then unlocks.
Every 20 updates, we replace one eighth of the 8,192 training courses
and restart affected episodes after bootstrapping.

**Stability.** Three early updates cut training success from roughly 75-80%
to 15-17% within two iterations. We clamped log probability ratios, added
dual clipping (Ye et al., 2020), stopped updates at minibatch KL divergence
0.05 and adapted the learning rate around a KL target of 0.01 (Rudin et al.,
2021). We saw no further drops of that size.

## 6. From simulation to Minecraft

The bot loads the actor from JSON and selects the most likely action for
each head every tick (`bridge/policy.js`). On a local Minecraft Java 1.21.4
server, it builds courses with `/fill` and teleports to the start. During
an episode it uses movement controls only. In builder mode the bot scans a
player-built course with marked endpoints and uses the learned router and
wall-jump skill. The offline bot runs the same JavaScript on
prismarine-physics without a server.

The **replay check** repeats recorded actions from the recorded start in
simulation and compares positions each tick. The [**policy check**](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/parkour/live.py#L306-L318)
runs the policy independently after ten idle ticks to match the bot's
start. The [full simulator benchmark](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/parkour/route_eval.py#L93-L106)
starts immediately.

**Simulator benchmark.** We supplied the platform order and used the
final checkpoint selected on validation (section 7.3). Each set covers 1,200 courses.

| Test courses | Completed | Success | 95% interval |
| --- | --- | --- | --- |
| [Standard](https://github.com/taraskHy/RL-Minecraft-project/blob/5b548454f0bfaba6694c92e2408f6d2c38ead6d2/results/runs/obstacles-g995/eval_log.csv#L15) | 1,181/1,200 | 98.42% | 97.67-99.08% |
| [Obstacles](https://github.com/taraskHy/RL-Minecraft-project/blob/5b548454f0bfaba6694c92e2408f6d2c38ead6d2/results/runs/obstacles-g995/eval_obstacles_log.csv#L15) | 1,143/1,200 | 95.25% | 94.08-96.33% |

We computed 95% bootstrap intervals for the fixed policy by resampling
200 courses within each difficulty level. **Level 5 accounted for 51
of 76 failures** (67.1%) on one sixth of the courses.
Its failure rate was 12.75% versus 1.25% across levels 0-4.

![Standard and obstacle failures at each difficulty level](../results/figures/failures_by_level.png)

*Figure 2. Failed courses by difficulty, with 200 courses per bar.*

## 7. Results

Unless labelled otherwise, results are simulator test scores using
deterministic actions. We chose settings and checkpoints on validation.
Early runs logged test curves during training, including 20 evaluations
of each test set for the final policy. Later runs tested the validation
winner once, with additional comparisons labelled below. Links to the
[experiment records](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/README.md) and code refer to the archived revision.

### 7.1 Main run

The baseline (`main-s0`, discount 0.99) trained for 3,000 updates, or
1.57 billion ticks in 2.6 hours on an RTX 5080. Its last checkpoint finished
**95.5%** of 1,200 courses and 80% on level 5. Levels 0-4 passed 90% by
80 million ticks. Level 5 reached 78% by 550 million ticks. The dip at
one billion ticks lasted one evaluation.

![Held-out success per difficulty level during the main run](../results/figures/main_learning_curve.png)

*Figure 3. Test success by difficulty every 50 updates of main-s0.*

### 7.2 Reward, curriculum and route ablations

Each setting used three seeds and 0.52 billion ticks per seed. Scores give
the mean and range across seeds. Training time to 80% is in billions of ticks.

| Setting | Final success | Level 5 | Ticks to 80% |
| --- | --- | --- | --- |
| full | 93.3% (91.9-94.2) | 72.0% (69.0-76.5) | 0.05 B |
| no distance reward | 93.6% (91.5-95.1) | 74.8% (70.0-79.5) | 0.14 B |
| no landing bonus | 91.8% (90.0-94.2) | 59.5% (47.0-74.5) | 0.05 B |
| no fall penalty | 90.9% (90.5-91.2) | 55.2% (54.0-57.0) | 0.05 B |
| uniform levels | 94.0% (93.0-95.0) | 72.0% (67.0-76.0) | 0.08 B |
| hidden route | 82.4% (80.6-83.6) | 43.0% (39.0-47.5) | 0.38 B |

![Reward and curriculum ablation](../results/figures/ablation_curves.png)

*Figure 4. Test success during training by ablation setting.*

The fall penalty had the clearest effect among reward terms. Removing it
cut level-5 success from 72.0% to 55.2%, with no overlap across seeds.
Removing the landing bonus lowered the mean but the ranges overlapped.
Distance shaping cut the time to 80% from 140 to 50 million ticks. Uniform sampling
took slightly longer than the curriculum and finished at a similar score.

Hiding the [platform slots](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/configs/sweep_extra.json#L6-L8) caused the
largest loss overall. The agent still saw the fraction of the route completed.
After turns, the next platform often lay outside the scan.

### 7.3 Hyperparameters and final policy

We tested [nine changes](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/configs/sweep_hparams.json) one at a time for
0.52 billion ticks on seed 0. The 4,096-environment run used 4,000 updates
to match this budget. Only discount 0.995 cleared our three-point validation
threshold, so we repeated it with seeds 1 and 2.

Discount 0.995 averaged [95.4% on validation](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/README.md#L49-L68)
across three seeds. The [0.99 default](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/hparams_defaults_validation.json)
averaged 91.8% across two. Matched gains were 2.83 and 4.50 percentage
points for seeds 1 and 2. Seed 0 lacked a matching default checkpoint.
On a 120-200 tick course, 0.995 retains 37-55% of the goal bonus at the
start, versus 13-30% at 0.99. The larger network led on level 5 in one run.

| Change | Validation | Test |
| --- | --- | --- |
| Default (2 validation seeds, 3 test seeds) | 91.8 | 93.3 |
| discount 0.98 | 89.2 | 90.4 |
| **discount 0.995 (3 seeds)** | **95.4** | **95.2** |
| entropy 0.001 | 94.3 | 94.1 |
| entropy 0.02 | 91.0 | 91.5 |
| KL target 0.005 | 89.7 | 90.8 |
| KL target 0.02 | 92.2 | 91.8 |
| network 256-128 | 92.5 | 91.3 |
| network 1024-512-256 | 94.5 | 95.4 |
| 4,096 environments | 91.5 | 92.0 |

We decided based on validation only.

We trained `main-g995` for 3,000 updates, then fine-tuned on obstacles for
1,000. [Iteration 699](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/runs/obstacles-g995/eval_val_log.csv#L15)
of `obstacles-g995` scored 97.6% on validation versus
96.6% for `obstacles-ft`, the 0.99 baseline. This selected checkpoint
(`results/final_policy.pt`) raised standard test success from 97.1% to
98.4% and obstacle success from 93.6% to 95.2%. Level 5 rose from 90.5%
to 93.5% and from 75.5% to 81.0%, respectively.

### 7.4 Jump types and course styles

From rest on a 1×1 block at 16 angles per jump type, the final policy landed
every level 0-4 attempt and 99.1% on level 5. It also landed three of the
49 types missed by all scripted strategies, including a diagonal four-block
gap onto a 3×3 platform from 15 angles.

![Every jump type: the policy against scripted strategies](../results/figures/jumps.png)

*Figure 5. Policy success versus scripted forgiveness for each jump type.
Dashed lines separate difficulty levels.*

Stress tests used 100 new courses per level and style. Completion ranged
from 93.0% to 98.3% across single blocks, constant turns, 15-jump courses,
arbitrary start angles and straight lines. Level 5 on single blocks was
hardest (75%).

### 7.5 Obstacles

In a separate stress test with obstacle probability 0.5 per jump, `main-s0`
completed 46.8% of courses versus 96.7% on standard terrain. Fine-tuning
at probability 0.3 raised the obstacle score to 95.3%.
The final policy reached 96.3% on the same stress test.

A further three-seed experiment raised the obstacle probability to 0.5 and
tripled the sampling weight of level 5. It gained 2.67 percentage points on family
46. On the level-5 obstacle test it reached 83.8%, close to the 82.8% from
extra training alone. We kept the original final policy.

### 7.6 Offline and live tests

The final policy completed 59/60 standard, [57/60 obstacle](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/games/v2-live-obstacles/summary.json)
and 3/4 hand-built courses both offline and in Minecraft. All outcomes
and tick counts matched the ten-tick policy check. The same 60 obstacle
courses yielded 54 finishes with an immediate start. Seven outcomes changed
between the two start protocols. The server made zero corrections. Maximum
replay errors were 7.1e-15 blocks offline and 2.1e-14 live. The failed
hand-built course required a jump around a wall, absent from training.

### 7.7 Learning to jump around walls

A *neo* requires jumping around the end of a wall and landing on its far
side. [Cross-entropy search](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/parkour/cem.py#L81-L100)
(Rubinstein, 1999) found landings on 16 of 18 single-neo layouts.
For each solved layout, the first successful batch contained 1 to 8
landings in 16,384 attempts. [One layout](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/configs/jump_cem.json#L167-L181)
first succeeded in batch 21, after 344,064 samples through that batch.
Extending the wall by one or two blocks produced no landings across 64
layouts, even with a run-up. This does not prove impossibility.

**Stalling.** Levels 6-8 add neos, four-block run-up jumps and wide
diagonals. Fine-tuning `obstacles-ft` raised level-7 success from 7% to
30%, entirely on courses without neos. Tested separately, the policy failed
all 13 single-neo types solved by scripts. On 11 it stalled at all 16 start
angles. Waiting avoided a likely -5 fall penalty. Even a terminal -5 stall
penalty retained only 13% of its value after 200 ticks at discount 0.99.
After 1,000 updates, `neo-stall` still failed all 13 types.

**Imitation.** Search over the agent's 252 actions yielded 50,706 successful
sequences from rest on the 16 feasible layouts. Adding behaviour cloning
on 12,800 demonstrations to PPO (`neo-bc`) solved all 13 scripted types
with 54.8% mean success from rest.

**Dataset aggregation (DAgger).** On a course the agent often approaches
a wall at speed. We searched from takeoff states visited by the policy,
added successful observation-action pairs to the dataset and trained for
500 updates per round (Ross et al., 2011). Initially, arbitrary actions
on irrelevant ticks drove level 0-8 success from 86.5% to 5%. We then
favoured the policy's own actions when they still allowed a landing.
We also reduced the imitation weight from 1 to 0.3, so the effects of
these changes cannot be separated.

The test set contained 210 courses with 337 neos across levels 6-8.
The last column counts only jumps the agent reached.

| Neo policy | Courses completed | Neos passed / reached |
| --- | --- | --- |
| stall penalty only (`neo-stall`) | 0/210 (0.0%) | 0/202 (0.0%) |
| + imitation (`neo-bc`) | 49/210 (23.3%) | 82/227 (36.1%) |
| DAgger 1 | 62/210 (29.5%) | 99/228 (43.4%) |
| DAgger 2, best checkpoint | 63/210 (30.0%) | 112/239 (46.9%) |
| DAgger 2, last checkpoint | 74/210 (35.2%) | 115/239 (48.1%) |
| DAgger 3, selected | 61/210 (29.0%) | 97/224 (43.3%) |

Round 3 won on validation (75/218 versus 72/218 for round 2's best)
despite a higher test score for round 2's last checkpoint. Completion
fell from 56/129 courses with one neo to 3/47 with two, 2/25 with three
and 0/9 with more. The selected neo policy completed the same 11/31
courses in simulation, offline and live, with zero server corrections.

Round 4 trailed round 3 on level 0-8 validation (85.2% versus 85.7%) but
led on single-neo validation (146/320 versus 133/320), so we used it for
the single-neo comparison.

### 7.8 Planning and learning single neos

**Planner.** At takeoff, `parkour/neo_assist.py` searches from the current
state. The bot checks the plan against prismarine-physics, then executes
it or brakes and retries. Planning every jump let the final policy finish
147/218 neo validation courses, up from zero.

We then tested ten-jump courses with one neo. A strict success
requires standing on its takeoff, landing on its target and finishing.
We kept settings that added at least four validation successes. Allowing
three restarts raised the count from 271 to 286 of 320, above the 89%
stopping threshold. The planner finished 86.25% on test versus 42.8%
for DAgger alone. The search seed alone moves its validation count by
about 6-11 courses (one standard deviation).

**Learned skill.** A second network controls the segment from the platform
before takeoff through the landing after the target. PPO trained on arrival
states from the final policy on 63,777 training courses. The first skill
scored 264/320 on family 41 but stalled on four layouts. DAgger added
planner labels on these layouts. After two rounds the skill scored 86.6%
on family 50. The next version, d4, completed **265/320 (82.8%)** on its
[fresh primary test](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/neo/skill_test.jsonl#L6) (family 51).

Of [304 courses where d4 reached takeoff](https://github.com/taraskHy/RL-Minecraft-project/blob/5b548454f0bfaba6694c92e2408f6d2c38ead6d2/results/neo/skill_details/single51-neo-skill-d4-u00400.json), it passed the wall on
281 (92.4%). Of 55 failures, 16 came before the wall, 23 at the jump
and 16 after landing. On family 51, d4 and the [planner](https://github.com/taraskHy/RL-Minecraft-project/blob/5b548454f0bfaba6694c92e2408f6d2c38ead6d2/results/neo/assist_details/single51-test-planner.json) both finished 240
courses. Only d4 finished 25, only the planner 44 and neither 11.

| Single-neo courses | Planner | Skill d4 | DAgger 4 alone |
| --- | --- | --- | --- |
| Validation 40 | 286/320 | 289/320 | 146/320 |
| Primary for d4 (51) | 284/320 | 265/320 | Not tested |
| Additional (41) | 276/320 | 274/320 | 137/320 |
| Additional (49, 50) | 572/640 | 565/640 | Not tested |
| Offline and live, first 64 of 41 | 55/64 | 55/64 | 26/64 |

The first four rows count strict simulator completions. The last counts
ordinary finishes in each bot. Families 41, 49 and 50 had already been
used to test earlier versions. [Pooling all four test sets](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/neo/skill_test.jsonl#L6-L9)
gives **1,104/1,280 (86.25%)** for d4 without search and
[1,132/1,280 (88.4%)](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/neo/assist_test.jsonl#L5-L8) for the planner.
Switching to d4 via the learned router gave 84.1%.

**Server checks.** The planner initially completed 58/64 in both bots.
After validation we also planned the first jump and rejected plans drifting
over 0.25 blocks at wall corners under Minecraft's collision order. The
revised bots matched simulation at 55/64 with zero corrections.

**Routing.** Without a course list, searching jumps that crossed a wall
gave 252/320 strict test successes and 52/64 completions in each bot.
An additional test also planned the approach jumps, reaching 280/320
and 59/64 respectively.

### 7.9 Routing from nearby blocks and the goal

The jumping policy expects the current platform and three ahead. We tested
two ways to fill those slots from visible blocks and the goal while keeping
the jumping policy fixed.

**Greedy planner.** On each new landing, the planner scans within 12
blocks, excluding beams, pillars and visited platforms. It checks reach
and clearance, then minimises the air gap minus twice the cosine of the
angle to the goal. It repeats this choice to fill later slots. It often
skips a necessary platform to get closer to the goal.

**Learned router.** An attention network scores the same candidates using
geometry, flags and greedy costs. Landings occur at variable intervals,
making routing a semi-Markov process (Sutton et al., 1999). The router
accumulates rewards between decisions with a per-tick discount of 0.997.
It removes the jumper's time cost and deducts 5 for a stall or timeout.
Training combines PPO with imitation of the next platform. Of 14 candidates,
we chose the highest validation mean that beat greedy on both sets
(97.89% standard and 95.56% obstacle).

**Direct policy.** We trained [`noroute-v2`](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/runs/noroute-v2/config.json#L48-L49)
from scratch with both the platform slots and route progress hidden.
It used a wider scan and a memory of three landings.
Beams and pillars accounted for 10 of its 23 live obstacle failures.

**The router completed 120 more courses than greedy planning.**
On [2,400 paired simulator courses](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/results/routing/router_test_paired.json#L33-L44), the router alone finished 155 and
greedy alone finished 35. Completion rose from 91.42% to 96.42%
(+5.00 percentage points, paired 95% bootstrap interval 3.92-6.08
points, McNemar p = 3.2e-19). Failures fell from 206 to 86.

The router improved completion at every level on both sets. Levels 4
and 5 accounted for half the gain. Failures [classified as wrong platform](https://github.com/taraskHy/RL-Minecraft-project/blob/5b548454f0bfaba6694c92e2408f6d2c38ead6d2/parkour/planner.py#L438-L456)
fell by 87.5%, from 160 to 20. Other failures rose from 46 to 66.
The last column compares failures with greedy planning.

| Test set | Given list | Greedy | Router | Direct | Fewer failures |
| --- | --- | --- | --- | --- | --- |
| Standard, 1,200 | 98.4% | 92.3% | 97.8% | 85.4% | 72% |
| Standard level 5 | 93.5% | 82.5% | 92.0% | 52.0% | 54% |
| Obstacles, 1,200 | 95.2% | 90.5% | 95.0% | 70.9% | 47% |
| Standard, live | 59/60 | 51/60 | 57/60 | 55/60 | 9 to 3 |
| Obstacles, live | 57/60 | 56/60 | 56/60 | 37/60 | 4 to 4 |

The router closed **92% of the gap** between greedy planning (2,194
finishes) and a supplied platform list (2,324). The router finished
2,314 courses, including 45 the list missed. The list solved 55 that
the router missed.
All live router outcomes matched simulation with zero corrections.

On validation, PPO alone beat the planner by 4.1 points but declined after
its peak. From a shared starting checkpoint, adding PPO to imitation gave
an inconclusive gain of 0.2 points (p = 0.36).

### 7.10 Combining specialist policies

We compared PPO alone with PPO plus policy distillation (Rusu et al.,
2016). The teachers were the ice policy for basic and ice courses, the
neo policy for advanced courses, and a specialist for beams, ice run-ups,
shaped blocks, slime and ladders. Each of the four groups received equal
weight. Standard and obstacle scores were pooled except for ice, where
30% of platforms used ice.

Distillation raised the [four-group mean](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/docs/combine_policies.md#L72-L79)
from 83.70% to **86.45%**. Weighting each course equally gave a gain of
2.04 points (6,335 versus 6,188 finishes in 7,200 courses). The
combined policy trailed the final policy by about one point on basic courses
(95.8% versus 96.8%) and ice (96.8% versus 97.8%). It exceeded the best
specialists on advanced courses (66.8% versus 63.9%) and new blocks
(86.4% versus 85.3%). Offline and live it matched simulation with 59/60
on each standard and obstacle set and 59/65 on showcase courses, with
zero server corrections.

A PPO gate choosing among seven frozen experts at the start and each
landing (Jacobs et al., 1991) led the combined network on validation
(87.75% versus 86.98%) but scored similarly on test (86.80% versus
86.45%, simulator only). The gate had [11 extra inputs](https://github.com/taraskHy/RL-Minecraft-project/blob/b6a974798529a19c1b7f0bf521d4c8933f4a3dbb/parkour/gate.py#L14-L17)
and could select the distilled policy itself. This comparison measures
the two systems as a whole.

### 7.11 Two neos, slime, posts and water

Training on two neos together, with zero to two jumps between them,
raised validation success from 208 to 251 of 320, versus 246 for the
planner. The selected skill (`neo_skill.pt`, update 350) also finished
278/320 fresh single-neo courses on family 54.

Slime preserves bounce speed. The standard observation omits block material.
Four training rounds, two with planner labels, scored 275/320 on
validation against a 90% target. Posts are ⅛ to ½ block wide. Adding
100 water features for drops, climbs and crossings yielded 268/288
in one round. Each test ran once. Live checks used the first 64 courses.

| Test family | Skill without search | Planner | Live skill |
| --- | --- | --- | --- |
| Two neos (53) | 236/320 (73.8%) | 245/320 (76.6%) | 48/64 |
| Slime (56) | 261/320 (81.6%) | 305/320 (95.3%) | 48/64 |
| Posts (58) | 285/320 (89.1%) | 311/320 (97.2%) | Not tested |
| Water (101) | 260/288 (90.3%) | 284/288 (98.6%) | 60/64 |

With routing, the two-neo skill scored 240/320 in simulation and 50/64
live. Both bots matched simulation with zero server corrections.

## 8. Discussion and limitations

**Transfer.** Across 2,173 live episodes in 66 runs (`results/games/`)
and 120 router episodes (`results/routing/`), only four outcomes differed
from simulation. All four differences and all five server corrections
occurred at wall corners. Minecraft resolves the larger horizontal
movement component first, which can change the landing. One mismatch
predated the planner's corner check. The other three involved skills
without that check. These results apply to Mineflayer on a local server.
They do not cover remote servers or human controls.

**Failure locations.** [Slime exits](https://github.com/taraskHy/RL-Minecraft-project/tree/5b548454f0bfaba6694c92e2408f6d2c38ead6d2/results/neo/skill_details) accounted for 51 of 59 slime failures and 26
of 35 post failures. Each [post course](https://github.com/taraskHy/RL-Minecraft-project/blob/5b548454f0bfaba6694c92e2408f6d2c38ead6d2/parkour/slime.py#L170-L181) has four posts and two bounces. The
other nine failures came on jumps onto posts. On water courses, 27 of
28 failures came on ordinary jumps.

**Exploration.** The fall penalty improved ordinary jumps but made waiting
cheaper than attempting a difficult neo. Training on short segments from
realistic arrival states and imitating successful plans let the policy
attempt those jumps without pausing for search. The planner still led
on every new terrain test, particularly slime, where the observation
omits the block material.

**Comparison with prior work.** MineRL and VPT use human demonstrations
or video. Our agent learns in simulation and reads motion and block
geometry directly. This isolates movement control and transfer to
Mineflayer. The completion rates tell us little about learning from pixels
or playing survival tasks.

**Scope.** Test seeds measure generalisation within a generator. Scripted
jumps from rest underestimate possible routes, and the final policy
trained on stone. The bot uses commands for construction and reset.
Planning pauses play. Training used an RTX 5080 and an RTX 4060 Ti for
routing.

**Uncertainty.** Most settings were trained once, so small differences
between them are not conclusive. Validation scores can be slightly high
because we chose on them, so our main results use separate test courses.
The live samples are small and mainly check agreement with simulation.

## 9. Conclusion

Our PPO jumper finished **98.4% of unseen standard courses** in simulation.
In Minecraft it completed **119 of 124 courses**, matching simulation on every outcome.

Fine-tuning raised completion from 46.8% to 95.3% on a separate beam and
pillar stress test. We compared each specialist with the base policy on
the same validation courses and with the planner on the same test courses.

| Challenge | Base validation | Skill validation | Skill test | Planner test |
| --- | --- | --- | --- | --- |
| One neo (d4) | 0/320 | 289/320 | 265/320 | 284/320 |
| Slime | 0/320 | 275/320 | 261/320 | 305/320 |
| Posts | 9/320 | 285/320 | 285/320 | 311/320 |
| Water | 7/288 | 268/288 | 260/288 | 284/288 |

**Our contributions**

- We built a parallel PyTorch simulator and checked its movement against
  Mineflayer's physics engine over 99,000 ticks.
- We trained specialists for difficult jumps. Without search, d4 cleared
  281 of the 304 walls it reached (92.4%) and finished **82.8%** of fresh single-neo courses.
- We replaced greedy planning with a learned router, reducing failures by **58%**.
  With the same jumper on 2,400 layouts, the bot completed **120 more courses**.

## Use of AI tools

The code, experiment records and this report were written with AI assistance
from OpenAI Codex and later Claude Code. The team directed and reviewed
the work. Every reported number comes from a file in the repository.

## References

- Baker, B. et al. (2022). Video PreTraining (VPT): Learning to Act by Watching Unlabeled Online Videos. NeurIPS.
- Bengio, Y., Louradour, J., Collobert, R., Weston, J. (2009). Curriculum Learning. ICML.
- Cheng, X., Shi, K., Agarwal, A., Pathak, D. (2024). Extreme Parkour with Legged Robots. ICRA.
- Cobbe, K., Hesse, C., Hilton, J., Schulman, J. (2020). Leveraging Procedural Generation to Benchmark Reinforcement Learning. ICML.
- Guss, W. H. et al. (2019). MineRL: A Large-Scale Dataset of Minecraft Demonstrations. IJCAI.
- Heess, N. et al. (2017). Emergence of Locomotion Behaviours in Rich Environments. arXiv:1707.02286.
- Jacobs, R. A., Jordan, M. I., Nowlan, S. J., Hinton, G. E. (1991). Adaptive Mixtures of Local Experts. Neural Computation 3(1), 79-87.
- Ng, A. Y., Harada, D., Russell, S. (1999). Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping. ICML.
- PrismarineJS. mineflayer 4.39.0 and prismarine-physics 1.11.1. https://github.com/PrismarineJS
- Ross, S., Gordon, G., Bagnell, D. (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS.
- Rubinstein, R. Y. (1999). The Cross-Entropy Method for Combinatorial and Continuous Optimization. Methodology and Computing in Applied Probability 1(2), 127-190.
- Rudin, N., Hoeller, D., Reist, P., Hutter, M. (2021). Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning. CoRL.
- Rusu, A. A. et al. (2016). Policy Distillation. ICLR.
- Schulman, J., Moritz, P., Levine, S., Jordan, M., Abbeel, P. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. ICLR.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Sutton, R. S., Precup, D., Singh, S. (1999). Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning. Artificial Intelligence 112(1-2), 181-211.
- Ye, D. et al. (2020). Mastering Complex Control in MOBA Games with Deep Reinforcement Learning. AAAI.
- Zhuang, Z. et al. (2023). Robot Parkour Learning. CoRL.
