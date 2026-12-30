# Distilling the specialist policies

`combined-distill` trained one network with PPO and three frozen teachers.
Its mean simulator test success was **86.45%**, compared with **83.70%**
for `combined-union`, the PPO-only control. The largest gain was on
advanced courses.

## 1. Course groups

`--skills basic,advanced,extra` generates each course from its own level
table so the teacher sees familiar combinations. Global IDs let the
curriculum and logs distinguish overlapping local levels.

| Group | Local levels | Global IDs | Teacher |
| --- | --- | --- | --- |
| Basic | 0-5 | 0-5 | `g995-ice` |
| Advanced (neos, run-ups, wide jumps) | 6-8 | 6-8 | `neo_policy` |
| Extra (head hitters, ice run-ups, shapes, slime, ladders) | 6-11 | 9-14 | `g995-extra` |
| Ice evaluation | Basic 0-5 | 15-20 | Evaluated separately |

Both runs started from `g995-extra` and used a uniform curriculum.
The adaptive curriculum can stall at level 7 before it reaches later
skills. Training used 30% obstacle probability per jump and 30% ice
probability per platform after the start on basic courses. The standard
255 inputs encode geometry and movement but omit block materials.
A course combining an advanced neo with an extra slime jump falls outside
these training distributions.

## 2. Distillation loss

The student and teachers have 512-256-128 hidden layers and five action
heads of sizes 3, 3, 2, 2 and 7. Each frozen teacher uses its own observation
normaliser. Before the environment advances, [the trainer](../parkour/train.py)
stores the current group's 17 teacher log probabilities per sample.

Each PPO minibatch adds the mean `KL(teacher || student)` over samples
with a teacher, summed across heads. `--distill-coef 1.0 --distill-decay`
reduces the weight linearly toward zero. The control omits these flags
and `--teachers`. Logs include `distill_kl` and `distill_w`.

## 3. Training and selection

[The queue configuration](../configs/training_queue.json) specifies the
checkpoint paths and job flags. The [distilled](../results/runs/combined-distill/config.json)
and [control](../results/runs/combined-union/config.json) runs each used
1,000 updates, discount 0.995, 8,192 environments, 64-tick rollouts,
32 minibatches, a pool of 1,024 courses and evaluation batches of 256.
Resuming distillation requires the original teacher checkpoints.

Validation uses 100 courses per level per set. Standard and obstacle
families are 2 and 5. Ice uses family 17 without obstacles. Each group's
teacher maximises its validation score, with basic and ice averaged for
the basic teacher. The initial student and each run's `best.pt` maximise
the unweighted mean of all four group scores. Ties favour the earlier
candidate. See the [validation matrix](../results/skills/validation_matrix.json).

## 4. Cross-evaluation

`parkour.skills matrix` evaluates deterministic policies on validation by
default. Repeat `--candidate NAME=CHECKPOINT` for each policy. For example,
compare the two exported networks from the repository root.

```sh
python -m parkour.skills matrix --candidate final=results/final_policy.pt --candidate combined=results/combined_policy.pt --out runs/comparison.json
python -m parkour.skills choose runs/comparison.json --out runs/selection.json
```

For parallel evaluation, give each `--part K/N` a separate output file
and pass all parts to `choose`. Use `--split test` only for reporting.
Skills training requires `--test-once`.

[Simulator test results](../results/skills/combined_test_comparison.json)
use 200 courses per level per set. Basic, advanced and extra include
standard and obstacle courses (families 1 and 4). Ice uses family 16.

| Run | Iteration | Validation mean | Basic (2,400) | Ice (1,200) | Advanced (1,200) | Extra (2,400) | Test mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Distilled | 899 | 86.98% | 95.75% | 96.83% | 66.83% | 86.38% | 86.45% |
| PPO only | 799 | 84.71% | 94.58% | 96.67% | 57.25% | 86.29% | 83.70% |

`python scripts/export_combined.py combined-distill` exports the selected
checkpoint to `results/combined_policy.pt` and the bot's `.json`, leaving
`results/final_policy.*` intact. [Provenance](../results/combined_policy_provenance.json)
records the source and hashes. [Skill tests](../tests/test_skills.py)
cover generation, teacher assignment, the KL loss and training lifecycle.
