# Data and weights

Paths are relative to `results/` unless marked otherwise. The
[results tables](README.md) summarise the experiments.
The [evaluation protocol](../docs/design.md#evaluation-protocol) explains
how validation scores select checkpoints and which courses are reserved for tests.

From the repository root, print the policy, training and bot tables with
`python -m parkour.result_tables` or `run.cmd tables` on Windows. Add
`--check` to check the archive and index. Both commands read the shipped
files without modifying them.

## Policies

PyTorch loads the `.pt` files. The JavaScript bot loads the corresponding
`.json` exports. The provenance files record source checkpoints and hashes.

| Files | Source and use |
| --- | --- |
| [`final_policy.pt`](final_policy.pt), `final_policy.json` | Standard and obstacle courses. `obstacles-g995`, iteration 699, discount 0.995. |
| `final_policy_v1.pt`, `final_policy_v1.json` | Earlier policy from `obstacles-ft`, iteration 999, discount 0.99. |
| `neo_policy.pt`, `neo_policy.json`, `neo_policy_provenance.json` | Whole-course policy from `neo-dagger3`, iteration 449. |
| `combined_policy.pt`, `combined_policy.json`, `combined_policy_provenance.json` | `combined-distill`, iteration 899. Selected by mean validation success across four groups. |
| `noroute_policy.pt`, `noroute_policy_provenance.json` | `noroute-v2`, iteration 2849. Uses a wide scan and landing memory. `parkour.live` exports the bot network. |
| `routing/router_policy.pt`, `routing/router_policy.json` | `route-full-f`, iteration 29. Chooses the final policy's next platform. |

### Specialist checkpoints

These networks take over from the final policy for part of a course.
[Simulator validation](neo/skill_validation.jsonl) selects snapshots by
task, so the selected update can differ from the trainer's `best.pt`.
The table lists SHA-1 prefixes for matching recordings to weights.

| Files | Run and update | Validation completions | SHA-1 |
| --- | --- | --- | --- |
| `neo_skill.pt`, `neo_skill.json` | `neo-skill-t1`, 350 | 251/320 on family 52 and 281/320 on family 40 | `846c9bb840fd` |
| `neo_skill_v3.pt`, `neo_skill_v3.json` | `neo-skill-d4`, 400 | 289/320 on family 40 | `fc940af6dbd3` |
| `neo_skill_v2.pt` | `neo-skill-d2`, 400 | 287/320 on family 40 | `962b57d218a0` |
| `neo_skill_v1.pt` | `neo-skill-a2`, 1,000 | 283/320 on family 40 | `2802accced61` |
| `slime_skill.pt`, `slime_skill.json` | `slime-skill-sp3c`, 75 | 275/320 on family 55 | `57e864224252` |
| `posts_skill.pt`, `posts_skill.json` | `slime-skill-sp3c`, 50 | 285/320 on family 57 | `564b41df5a80` |
| `water_skill.pt`, `water_skill.json` | `water-skill-w1`, 300 | 268/288 on family 100 | `ee166089143c` |

For v1 or v2, pass the checkpoint to `parkour.live` with `--skill`.
The runner writes `skill.json` to the run folder.

Older game summaries retain the filenames used during play.
`final_policy.pt` held v1 before 28 October 2026 at 10:41.
The single-neo bot trials used `neo_skill.pt` for v1, v2 (`d2`) and v3
(`d4`). The two-neo trials used the current `t1` weights.

## Training logs

[Training archives](runs/) use `results/runs/NAME/`. Check `config.json` for the seed,
reward, curriculum, batch size and evaluation interval. The archive includes
selected logs. For runs with a single test evaluation, see `summary.json`
for overall and per-level scores.

| File | Contents |
| --- | --- |
| `train_log.csv` | One row per PPO update. Episode success, falls, truncation, return, duration, progress, curriculum frontier, losses, entropy, KL, clipping and learning rate. |
| `eval_val_log.csv` | Overall and per-level validation success. Some runs also record skill groups. |
| `eval_log.csv`, `eval_obstacles_log.csv` | Standard and obstacle tests. Older runs logged intermediate results. With `--test-once`, only the validation winner plays at completion. |
| `summary.json` | Selected checkpoint and evaluation totals. |

The original runs used 524,288 ticks per update and usually evaluated
every 50 updates. `hp-envs4096` used 131,072 ticks and evaluated every
200 updates. `progress-demo` evaluated every 25.

| Run names | Experiment |
| --- | --- |
| `main-s0`, `obstacles-ft`, `main-g995`, `obstacles-g995` | Each discount used 3,000 updates on standard courses then 1,000 with obstacles. |
| `full-s1`, `full-s2`, `sparse-*`, `nolanding-*`, `nofall-*`, `uniform-*`, `noroute-s*` | Reward, curriculum and route ablations, 1,000 updates per seed. The first 1,000 updates of `main-s0` supply the full arm's seed 0. |
| `hp-*`, `l5-*` | Hyperparameter sweeps and level 5 follow-ups. `hparams_defaults_validation.json` gives the default comparison. |
| `noroute-v2`, `advanced-ft*`, `neo-stall`, `neo-bc`, `neo-dagger*` | Learning without a route, advanced jumps, stall penalties, demonstrations and successive rounds of DAgger. |
| `g995-adv`, `g995-ice*`, `g995-extra` | Specialist fine-tunes. All 20 ice seeds retain configurations, validation curves and summaries. Seeds 0 and 11 also have per-update logs. |
| `combined-distill`, `combined-union`, `skills-hh-ft`, `neo-combined-r1` | Distillation, PPO control and two follow-up fine-tunes. |
| `gate-r1`, `gate-r1-swap1` | Expert selection and replacement. |
| `neo-skill-a*`, `neo-skill-d*`, `neo-skill-t*` | PPO on arrival states, planner imitation and training on two neos. For a1 to a5, use the training logs and [skill validation scores](neo/skill_validation.jsonl). |
| `slime-skill-*`, `water-skill-*` | Slime and post specialists, and water specialists with 355 inputs. |
| `_v1_unstable/`, `neo-dagger-collapsed` | Training logs from early runs that collapsed. |
| `progress-demo` | A 400-update demonstration run. |

The training machine keeps the full archive outside Git. From the
repository root, `runs/NAME/checkpoints/` holds `best.pt`, `latest.pt`
and saved `updates_*.pt` snapshots. Other local inputs include
`runs/neo_demos.json`, `runs/neo_demos_train.json`, `runs/neo_dagger_r*.pt`,
`runs/neo_skill_bank_v1.pt` and `runs/neo_skill_dagger_*.pt`.
Only run `python -m parkour.report` with the full training archive. It
copies logs and rebuilds the published tables and figures. For new runs,
use a separate output directory with `--out`.

## Analysis of archived results

**Completion rates.** For iteration 699 in the [standard](runs/obstacles-g995/eval_log.csv)
and [obstacle](runs/obstacles-g995/eval_obstacles_log.csv) logs, multiply each
level's success rate by 200. Sum the six counts and divide by 1,200 per set.
For a level with `k` finishes, resampling 200 courses with replacement gives
a `Binomial(200, k/200)` finish count. Convolve the six distributions and
divide the 2.5th and 97.5th percentiles by 1,200. These 95% bootstrap
intervals measure variation across courses for a fixed policy.

**Specialists.** Match `per_course` entries by family and index in the
[deterministic course order](../parkour/neo_assist.py). For family 51,
compare [d4](neo/skill_details/single51-neo-skill-d4-u00400.json) with
the [planner](neo/assist_details/single51-test-planner.json). Strict finishes
require both `success` and `neo_done`. For unsuccessful d4 courses, use
`neos_reached` and `neos_passed` to distinguish stops before, at and after
the wall. Across [specialists](neo/skill_details/), `stopped_at_kind` records
the type of jump where a run ended.

**Routing.** In the [paired simulator results](routing/router_test_paired.json),
use `local.combined` for the bots' fall rule. Subtract the 35 greedy-only
finishes from the 155 router-only finishes to get 120 additional completions.
Dividing by 206 greedy failures gives the relative reduction in failures.

## Reproducibility by experiment

The repository includes the saved scores below. See the [final policy commands](../README.md#reproduce-the-results)
and the [specialist, router and distillation commands](#reproduce-the-specialist-scores)
for simulator evaluation. Each specialist runs alongside `final_policy.pt`.
The original training inputs under the repository's `runs/` directory are
separate from the logs in `results/runs/`.

| Experiment | Saved results | Included evaluation weights | Original training inputs |
| --- | --- | --- | --- |
| Final PPO policy | [Standard and obstacles](runs/obstacles-g995/) | `final_policy.pt` | The [two-stage recipe](../README.md#retrain-on-a-gpu) generates the starting checkpoint for fine-tuning. |
| Learned router | [Paired tests](routing/router_test_paired.json) | `routing/router_policy.pt` and `final_policy.pt` | The [router](routing/README.md#reproduce) trains from scratch with the included jumper. |
| Wall jumps | [Strict finishes](neo/skill_test.jsonl) | `neo_skill_v3.pt` (d4), `neo_skill.pt` (t1) | External arrival states and planner labels for [d4](runs/neo-skill-d4/config.json) and [t1](runs/neo-skill-t1/config.json). |
| Slime and posts | [Course outcomes](neo/skill_details/) | `slime_skill.pt`, `posts_skill.pt` | External [sp2 checkpoint, arrival states and planner labels](runs/slime-skill-sp3c/config.json). |
| Water | [Course outcomes](neo/skill_details/water101-test-water_skill.json) | `water_skill.pt` | External [water arrival states](runs/water-skill-w1/config.json). |
| Distilled policy | [Four groups](skills/combined_test_comparison.json) | `combined_policy.pt` | [Teachers](runs/combined-distill/config.json) include the shipped `neo_policy.pt` and external `g995-ice` and `g995-extra` checkpoints. |
| Expert gate | [Original](runs/gate-r1/summary.json) and [swap](runs/gate-r1-swap1/summary.json) | Archive only. Evaluation requires the gate checkpoint and all seven experts. | External checkpoints for five [original](../configs/gate_experts.json) or six [post-swap](../configs/gate_experts_swap1.json) experts. The configs record exact paths and hashes. |

## Reproduce the specialist scores

From the repository root, use the [simulator evaluator](../parkour/neo_assist.py)
with the final policy and the matching specialist. This command checks the
fresh d4 test. Use a new output file each time because the evaluator appends
one JSON record per run.

```bash
python -m parkour.neo_assist --off --set single --family 51 --skill results/neo_skill_v3.pt --device cpu --out runs/d4-51.jsonl
```

Compare `completed_neo_done` with the [recorded counts](neo/skill_test.jsonl).
For d4, family 51 gave **265/320 (82.8%)**.
Repeating the command for families 41, 49 and 50 gives 274, 274 and 291
strict completions. Pooling all four sets gives **1,104/1,280 (86.25%)**.
Those three additional sets had already been used to test earlier versions.

For the other tests in section 7.11, substitute these arguments and a
different output path. Keep `--off` to disable search.

| `--set` | `--family` | `--skill` | `--skill-blocks` | Strict finishes |
| --- | ---: | --- | --- | ---: |
| two | 53 | `results/neo_skill.pt` | neo | 236/320 |
| single | 54 | `results/neo_skill.pt` | neo | 278/320 |
| slime | 56 | `results/slime_skill.pt` | special | 261/320 |
| posts | 58 | `results/posts_skill.pt` | special | 285/320 |
| water | 101 | `results/water_skill.pt` | water | 260/288 |

The [router comparison](../parkour/route_eval.py) and [distilled policy](../parkour/skills.py)
also use shipped weights. Compare the outputs to the [paired tests](routing/router_test_paired.json)
and the [four-group scores](../docs/combine_policies.md). Retraining the original
specialists requires the training inputs listed above.

```bash
python -m parkour.route_eval --router results/routing/router_policy.pt --set test --rules local --out runs/router-check
python -m parkour.skills matrix --split test --candidate distilled=results/combined_policy.pt --out runs/distilled-check.json
```

## Simulator checks

| Files | Measurement |
| --- | --- |
| [`physics_parity.json`](physics_parity.json) | Comparison with prismarine-physics 1.11.1 over 99,000 CPU and GPU ticks. Maximum position error was 1.42e-14 blocks. |
| `physics_parity_ice.json`, `physics_parity_shapes.json`, `physics_parity_slime.json`, `physics_parity_climb.json` | Separate physics comparisons over 60,000 ticks each. |
| [`jump_eval.json`](jump_eval.json) | All 243 basic jump candidates from 16 start angles, including 49 missed by scripted strategies. |
| `stress.json`, `stress_v1.json`, `stress_main.json` | Standard and six unfamiliar course styles, 100 courses per level and condition. |
| `extra/` | Extra jump types at 16 angles (`jump_eval_final_policy.json`) and whole courses with and without planning (`course_preview_family1.json`). |
| `level5_closer_look.json`, `level5_control.json` | Level 5 fine-tunes and controls on validation families 46 and 47, 2,000 courses each. |
| `level5_by_position.json`, `level5_pause_test.jsonl`, `jump_failures.json` | Family 11 position and pause studies, plus test failures by jump type, position and obstacle. Original analysis scripts are at commit `640e040`. |
| `corner_scan.json` | Wall-corner collisions in the original 40-run scan. Compares the planner's velocity check with actual displacement and server corrections. |

## Routing and combined policies

- `planner/` contains `validation_tuning.jsonl` and `sim_test_*.json` for
  1,200 standard and 1,200 obstacle courses. The `_v1` files use the first
  policy. The `_tuned` files use distance cost and alignment weight 2.0.
- [Learned routing](routing/README.md) in `routing/` includes the greedy
  baseline (`planner_*.json`), diagnostics and bot records (`route_*`),
  evaluations, weights and provenance (`router_*`), and training logs
  under `runs/`. Each routing folder has a `README.md` with the selection rules.
- [Neo routing](neo_routing/README.md) in `neo_routing/` records simulator
  searches in `validation.jsonl` and `test.jsonl`, skill evaluations in
  `skill_validation.jsonl` and `skill_test.jsonl`, and individual decisions
  in `details/NAME.json.gz`. See `breakdown.json` for failures,
  `ordinary.json` and `ordinary-D.json` for standard-course checks, and
  [`results/games/`](games/) for bot recordings.
- [Distillation](../docs/combine_policies.md) in `skills/` uses
  [`validation_matrix.json`](skills/validation_matrix.json) to select
  teachers and initial weights. `combined_test_comparison.json` combines
  existing test scores with `test_matrix_*.json` for missing comparisons
  on families 1, 4 and 16. `gate_headroom.json` estimates the best
  possible expert selection on validation.

## Neo jumps and other skills

Files in [`neo/`](neo/) record simulator experiments. A strict neo
completion requires the takeoff and target in order. Read the run tag
to distinguish a fresh test from an additional evaluation.

| Files | Contents |
| --- | --- |
| `course_eval.json`, `round3_eval.json`, `by_neo_count.json` | Whole-course policies on 210 held-out courses with a neo, validation comparisons and results by neo count. |
| `jump_eval_*.json`, `one_policy_comparison.json` | Advanced jumps at 16 angles and cross-evaluation across levels 0-5 and 6-8. |
| `demonstrations.json`, `demos_collection.txt`, `wide_takeoff_search.json` | 50,706 verified sequences, 12,800 used for training, and a separate search from wider takeoffs. |
| `neo_dagger_r1b.txt`, `neo_dagger_r2.txt`, `neo_dagger_r3.txt` | DAgger collection logs for the first three rounds. |
| `label_agreement.json`, `detector_check.json` | Label agreement before and after simplification, and the takeoff detector comparison. |
| `assist_validation.jsonl`, `assist_test.jsonl`, `assist_details/*.json` | Planner settings and scores. Detailed traces show courses and searches for selected runs. Rows marked `587c9b1` used batches of 32. |
| `skill_validation.jsonl`, `skill_test.jsonl`, `skill_details/*.json` | Skills without search. Logs identify each checkpoint and hash. Selected traces show individual course outcomes. |
| [`slime_choice.json`](neo/slime_choice.json), [`water_choice.json`](neo/water_choice.json) | Selection from 92 slime and post candidates and 16 water candidates. |

| Course family | Validation | Test |
| --- | ---: | --- |
| Official neo, random neo, mixed | 2, 13, 15 | 1, 12, 14 |
| Single neo | 40 | 41, 49-51, 54 |
| Two neos | 52 | 53 |
| Slime, posts | 55, 57 | 56, 58 |
| Water | 100 | 101 |

## Bot recordings

[Game folders](games/) contain a `summary.json` for each completed run.
All 66 live runs include `courses.json`, `episodes.jsonl.gz` (actions,
positions, velocities and plans) and `server.log.gz` from Minecraft Java
1.21.4. Offline trials use the same JavaScript with prismarine-physics.
Seven older offline trials retain only their summaries. For scores by
level, see [`offline_summary.md`](offline_summary.md) and
[`live_summary.md`](live_summary.md).

| Folder names under `games/` | Recordings |
| --- | --- |
| `v2-live*`, `v2-offline*` | Final policy on 60 standard, 60 obstacle and four hand-built courses. Both bots finished 59, 57 and 3, matching simulation. |
| `live-final*`, `live-showcase`, `live2-*`, `recheck-*` | First policy and rechecks after the collision tolerance fix. The earlier showcase omitted the neo course. |
| `planner-live*`, `planner-offline*`, `v2-planner-*`, `v2-tuned-planner-*`, `noroute-*` | Greedy planning before and after tuning, and the learned policy without a course list. |
| `combined-stone-*`, `combined-obstacles-*` | Distilled policy on the same 120 held-out courses. |
| `neo-live-final`, `neo-offline-final`, `neo-assist-offline-all-brake` | Neo policy (11/31 in both modes) and planner with braking (25/31 offline) on [the neo courses](../configs/neo_live_courses.json). |
| `single41-*-policy`, `single41-*-planner`, `single41-*-planstart`, `single41-*-corner` | Policy, planner, planning before the first action and the 0.25-block corner check. |
| `single41-*-routeneo*`, `single41-*-skill*` | Learned router with planning, and single-neo skills with or without routing. |
| `two53-live-skill-t1`, `two53-offline-skill-t1`, `two53-live-skill-t1-router`, `two53-offline-skill-t1-router` | Two-neo skill on the first 64 test courses. Both modes completed 48 with the course list and 50 with routing. |
| `slime56-live-skill-sp3c`, `slime56-offline-skill-sp3c`, `water101-live-skill-w1-u300`, `water101-offline-skill-w1-u300` | Both modes completed 48/64 slime courses and 60/64 water courses. |
| `skill-replays-*-65`, `skill-replays-untrained-*`, `skill-replays-neo-network-*`, `skill-replays-neo-planner-*` | 65 showcase courses, eight courses on unseen shapes and 16 single-neo courses. Inputs are in `skill-replays-courses*.json`. |
| `film-*`, `progress-demo-games__*` | First-person recordings and the same courses replayed at successive training stages. |
| `live-smoke`, `live-rainbow-test`, `viewer-test` | Early live checks and viewer tests. |

The first 64 courses for the specialist trials are in
`single41-first64-courses.json`, `two53-first64-courses.json`,
`slime56-first64-courses.json` and `water101-first64-courses.json` under
`games/`. On the first 64 courses of family 41, [d4 finished 55](games/single41-live-skill-d4/summary.json)
in Minecraft and [v1 finished 50](games/single41-live-skill/summary.json).
These counts use ordinary finishes. The simulator's
strict metric also checks the order of takeoffs and targets.
[The filmed neo course](../configs/neo_film_course.json) also appears in
the 31-course neo set.

## Reports, figures and replays

- [Report source](../docs/report_draft.md), [PDF](../docs/report_draft.pdf)
  and [`report_draft.docx`](report_draft.docx). From the repository root,
  `python scripts/report_docx.py --pdf` exports Word and PDF and checks
  the body length (8 to 20 pages excluding references). It uses Pandoc,
  python-docx, LibreOffice and pdftotext.
- `figures/` contains `training__v1_unstable_main-s0.png`, `main_learning_curve.png`,
  `ablation_curves.png`, `jumps.png`, [`routing_failures.png`](figures/routing_failures.png)
  and [`failures_by_level.png`](figures/failures_by_level.png).
- Open [`showcase.html`](showcase.html) for the project overview and
  [`learning.html`](learning.html) for the training method.

| Page | Recordings |
| --- | --- |
| [`real_replays.html`](real_replays.html) | 448 live episodes across eight sets, including failures and changes between policies. |
| [`progress.html`](progress.html) | The same courses at successive training stages. |
| [`theatre.html`](theatre.html) | Seven ghost races and [395 replays](theatre.html#replays), including 124 live recordings with the first policy. |
| [`replays.html`](replays.html) | 210 recordings on 89 courses. The showcase uses preview stills in `replays/` (`*.jpg`). |
| [`showcase_replays.html`](showcase_replays.html) | 45 offline recordings of the advanced and ice policies. The [builder](../scripts/make_showcase_replays.py) uses the pinned export or verifies the recordings embedded in this page when the revision is unavailable. |

[`videos/`](videos/) holds 1080p MP4 files. `ghost_race_00_tour.mp4` compares
ten offline snapshots of `progress-demo`. `real_minecraft_*.mp4` records
the live bot in first person. Suffixes identify the learned router
(`_router`), final policy (`_final`) and distilled network (`_one_network`).
The `replay_*.mp4` clips show neo, planner and no-route episodes in 3D.

## Training operations

The original machine ran Windows 11, Python 3.12 and PyTorch 2.11.0 with
CUDA 12.8 on an RTX 5080 (16 GB) and 24 logical CPU cores. Both settings
below collected 524,288 ticks per update.

| Run | Course pool | Environments | Ticks per rollout | Minibatches |
| --- | ---: | ---: | ---: | ---: |
| [Final fine-tune](runs/obstacles-g995/config.json) | 8,192 | 16,384 | 32 | 8 |
| [Ice, compact storage](runs/g995-ice/config.json) | 1,024 | 8,192 | 64 | 32 |

The [Windows queue](../scripts/training_queue.py) runs up to two trainers.
Check `runs/training_queue_state.json` before restarting. Resuming restores
the model and optimizer and rebuilds the course pool. In
`runs/training_control.json`, `hold` pauses new starts, `"auto_seeds": false`
prevents extra seed runs, and `small_memory` uses the second row's
rollout and minibatch settings. The `gaming` mode switches at a checkpoint
to eight threads and 90% GPU duty. The memory cap is independent.

The original training PC used a ten-core mask (`0xC03C0F`) with an 85% CPU
limit, [keep-awake](../scripts/keep_awake.py) and a [GPU watchdog](../docs/MISSION_ROUTING.md#6-setup)
that paused training above 65 °C and resumed below 58 °C. These limits
excluded real-time play.

`operations/` contains the [specialist comparisons](../docs/abilities_plan.md)
for advanced jumps, extra jumps and ice seeds 0 and 1 (`g995-*-comparison.json`),
plus `extra-feasibility-reconciliation.json`.
