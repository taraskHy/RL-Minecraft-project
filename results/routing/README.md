# Learned routing

The [router](router_policy.pt) chooses platforms from local blocks and
the goal. The [final policy](../final_policy.pt) executes each jump.
Changing only the route selection let the same jumper finish **120 more
courses out of 2,400**. The greedy planner failed 206 courses and the
learned router failed 86, a **58% reduction** in the GPU simulator.

![Failures out of 2,400 with greedy planning, learned routing and a supplied platform list](../figures/routing_failures.png)

## Simulator results

[Evaluation protocol](../../docs/MISSION_ROUTING.md#8-evaluation) ·
[Paired validation](router_validation_route-full-f_it29_paired.json) ·
[Paired test](router_test_paired.json)

| Split and family | Courses | Router | Greedy | Course list | Gain over greedy, points (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Validation 2, standard](router_validation_route-full-f_it29_standard.json) | 1,800 | 97.89% | 92.78% | 97.89% | +5.1 (3.9-6.3) |
| [Validation 5, obstacles](router_validation_route-full-f_it29_obstacles.json) | 1,800 | 95.56% | 89.00% | 95.56% | +6.6 (5.2-7.9) |
| [Test 1, standard](router_test_standard.json) | 1,200 | 97.83% | 92.33% | 98.42% | +5.5 (4.0-7.0) |
| [Test 4, obstacles](router_test_obstacles.json) | 1,200 | 95.00% | 90.50% | 95.25% | +4.5 (2.9-6.1) |
| Test combined | 2,400 | 96.42% | 91.42% | 96.83% | +5.0 (3.9-6.1) |

Each pair uses the same course and the bots' `local` fall rule. Intervals
use 10,000 bootstrap samples. The router alone finished 155 test courses
and the planner alone finished 35 (exact McNemar p = 3.2e-19).
With the secondary `remaining` fall rule, the router completed 98.00% and
95.17%, versus 94.67% and 92.42% for the planner.

The router improved completion at every level on both sets. The largest
gain was on standard level 5, from 165 to 184 finishes out of 200.
Levels 4 and 5 together accounted for 60 of the 120 additional finishes.

| [Failure classification](../../parkour/planner.py#L438-L456) | Greedy | Router |
| --- | ---: | ---: |
| Wrong platform | 160 | 20 |
| Jump failure | 42 | 61 |
| No eligible target | 4 | 5 |
| **Total** | **206** | **86** |

The wrong-platform count fell by **87.5%**, from 80 to 12 on standard
courses and from 80 to 8 on obstacle courses. This category records a
failed run where the first route discrepancy was choosing a different
next platform from the course list. The shared beam filter can exclude
a valid landing.

With the platform order supplied, the jumper completed 2,324 courses.
Greedy planning completed 2,194 and learned routing 2,314. That closed
120 of the 130 courses separating greedy planning from the supplied
route (92%). Comparing the router directly with the supplied list,
45 courses succeeded only with the router and 55 only with the list.

## Checkpoint selection

Training used family 0. Initial screening used 100 validation courses
per level. Fourteen checkpoints reached full validation. The freeze rule
selected the highest mean completion rate among checkpoints that beat
the greedy planner on both sets. Scores within 0.1 percentage points
favored the earlier checkpoint. The winner, **`route-full-f` iteration 29**,
ran once on each test set. Selection makes validation performance optimistic.

[Exported actor](router_policy.json) · [Checkpoint hashes](router_policy_provenance.json) ·
[Training configurations and logs](runs/)

| Run | Initialization and training | Full validation, standard / obstacles |
| --- | --- | --- |
| [A](router_validation_route-bc-a_it99.json) | PPO and imitation from scratch, greedy slots 2-3 | 97.33% / 94.50% at 99 |
| [B](router_validation_route-fill-b_it134_paired.json) | A at 99, learned slots 2-3, lower entropy bonus | 97.56% / 95.56% at 134 |
| [C](runs/route-ppo-c/eval_log.csv) | B at 134, removed imitation for slot 1 | Screening scores fell |
| [D](route_paired_fill-b-it134_vs_imit-d-it0104_validation.json) | Same start as B, PPO policy loss disabled | 97.28% / 95.50% at 104 |
| [E](router_validation_route-ppo-e_it39_paired.json) | PPO alone from scratch, greedy slots 2-3 | 96.61% / 93.39% at 39 |
| [F](runs/route-full-f/config.json) | PPO and imitation from scratch, learned slots 2-3 | 97.89% / 95.56% at 29 |

E beat greedy on both sets but declined after iteration 39. After the
shared warm start, B's advantage over D was inconclusive (+0.2 points,
95% CI -0.1 to +0.5, p = 0.36). The [oracle check](route_oracle_diagnostic_validation.json)
uses course order to diagnose errors. The deployed router has no such input.

## Bot checks

The offline bot uses prismarine-physics. The live bot runs on Minecraft
Java 1.21.4. Both matched simulator outcomes on every course, with zero
live server corrections. These small samples check deployment. The
larger simulator sets establish the performance difference.

| First 10 test courses per level | Router offline | Router live | Greedy live | Course list live |
| --- | ---: | ---: | ---: | ---: |
| Standard | [57/60](route_offline_summary.json) | [57/60](route_live_summary.json) | [51/60](../games/v2-tuned-planner-live/summary.json) | [59/60](../games/v2-live/summary.json) |
| Obstacles | [56/60](route_offline_obstacles_summary.json) | [56/60](route_live_obstacles_summary.json) | [56/60](../games/v2-tuned-planner-live-obstacles/summary.json) | [57/60](../games/v2-live-obstacles/summary.json) |

In an earlier offline check, A at iteration 99 completed
[57/60 standard courses](https://github.com/taraskHy/RL-Minecraft-project/blob/709f700dad7a91bab0f9c8056c9bfba12d665fb1/results/routing/route_a_offline_summary.json)
and [55/60 obstacle courses](https://github.com/taraskHy/RL-Minecraft-project/blob/709f700dad7a91bab0f9c8056c9bfba12d665fb1/results/routing/route_a_offline_obstacles_summary.json).
This check did not affect checkpoint selection.

## Reproduce

Run from the repository root in the project environment. Validation
writes per-course standard and obstacle results and a paired comparison
under `runs/`. Use `--set test` only for a frozen checkpoint.

```bash
python -m parkour.route_eval --router results/routing/router_policy.pt --set validation --out runs/router-validation
python -m parkour.live --offline --checkpoint results/final_policy.pt --router results/routing/router_policy.pt --courses-file results/games/v2-tuned-planner-live/courses.json --out runs/router-offline
```

Use [the obstacle file](../games/v2-tuned-planner-live-obstacles/courses.json)
for the second set and a new output folder for each run. Remove `--offline`
for a live check after accepting the [Minecraft EULA](https://aka.ms/MinecraftEULA).

To retrain F, use its configured 250-iteration budget. The archived
[training log](runs/route-full-f/train_log.csv) ends at iteration 125.
The selected weights came from `checkpoints/it0029.pt`.

```bash
python -m parkour.route_train --run route-full-f --iterations 250 --num-envs 16384 \
  --rollout-ticks 64 --pool-size 4096 --minibatches 8 --bc-coef 1.0 --bc-decay \
  --bc-until 100 --bc-floor 0.3 --fill policy --fill-bc 1.0 --ent-coef 0.001 \
  --lr 0.0003 --eval-every 15 --val-per-level 100 --duty 0.75 --seed 4
```
