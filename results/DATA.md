# Data and weights

Paths are relative to `results/` unless marked otherwise. The
[results tables](README.md) summarise the experiments.
[Run and game tables](../HANDOFF.md#8-archived-runs-and-games) list
individual scores. Select checkpoints on validation and report test
scores separately.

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
| `neo_skill_v2.pt`, `neo_skill_v2.json` | `neo-skill-d2`, 400 | 287/320 on family 40 | `962b57d218a0` |
| `neo_skill_v1.pt`, `neo_skill_v1.json` | `neo-skill-a2`, 1,000 | 283/320 on family 40 | `2802accced61` |
| `slime_skill.pt`, `slime_skill.json` | `slime-skill-sp3c`, 75 | 275/320 on family 55 | `57e864224252` |
| `posts_skill.pt`, `posts_skill.json` | `slime-skill-sp3c`, 50 | 285/320 on family 57 | `564b41df5a80` |
| `water_skill.pt`, `water_skill.json` | `water-skill-w1`, 300 | 268/288 on family 100 | `ee166089143c` |

Older game summaries retain the filenames used during play.
`final_policy.pt` held v1 before 28 October 2026 at 10:41.
The single-neo bot trials used `neo_skill.pt` for v1, v2 (`d2`) and v3
(`d4`). The two-neo trials used the current `t1` weights.

## Training logs

[Training archives](runs/) use `results/runs/NAME/`. Check `config.json` for the seed,
reward, curriculum, batch size and evaluation interval.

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
| `g995-adv`, `g995-ice*`, `g995-extra` | Specialist fine-tunes including 20 ice seeds. |
| `combined-distill`, `combined-union`, `skills-hh-ft`, `neo-combined-r1` | Distillation, PPO control and two follow-up fine-tunes. |
| `gate-r1`, `gate-r1-swap1`, `gate-smoke-*` | Expert selection and replacement. The smoke runs measure speed only. |
| `neo-skill-a*`, `neo-skill-d*`, `neo-skill-t*` | PPO on arrival states, planner imitation and training on two neos. |
| `slime-skill-*`, `water-skill-*` | Slime and post specialists, and water specialists with 355 inputs. |
| `_v1_unstable/`, `final-v2`, `neo-control-aborted`, `neo-dagger-collapsed` | Failed or abandoned runs retained for diagnosis. |
| `progress-demo`, `film-pov` | A 400-update demonstration run and a separate archive of first-person recordings. |

The training machine keeps the full archive outside Git. From the
repository root, `runs/NAME/checkpoints/` holds `best.pt`, `latest.pt`
and saved `updates_*.pt` snapshots. Other local inputs include
`runs/neo_demos.json`, `runs/neo_demos_train.json`, `runs/neo_dagger_r*.pt`,
`runs/neo_skill_bank_v1.pt` and `runs/neo_skill_dagger_*.pt`.
`python -m parkour.report` refreshes the tables from that archive.

## Simulator checks

| Files | Measurement |
| --- | --- |
| [`physics_parity.json`](physics_parity.json) | Comparison with prismarine-physics 1.11.1 over 99,000 CPU and GPU ticks. Maximum position error was 1.42e-14 blocks. |
| `physics_parity_ice.json`, `physics_parity_shapes.json`, `physics_parity_slime.json`, `physics_parity_climb.json` | Separate physics comparisons over 60,000 ticks each. |
| `jump_eval.json`, `jump_eval_v1.json`, `jump_eval_main.json` | All 243 basic jump candidates from 16 start angles, including 49 missed by scripted strategies. |
| `stress.json`, `stress_v1.json`, `stress_main.json` | Standard and six unfamiliar course styles, 100 courses per level and condition. |
| `ice_preview.json`, `extra/` | Ice coverage tests, extra jump types at 16 angles (`jump_eval_final_policy.json`) and whole courses with and without planning (`course_preview_family1.json`). |
| `level5_closer_look.json`, `level5_control.json` | Level 5 fine-tunes and controls on validation families 46 and 47, 2,000 courses each. |
| `level5_by_position.json`, `level5_pause_test.jsonl`, `jump_failures.json` | Family 11 position and pause studies, plus test failures by jump type, position and obstacle. Original analysis scripts are at commit `640e040`. |
| `corner_scan.json` | Replayed wall-corner collisions against server logs. Compares the planner's velocity check with actual displacement and server corrections. |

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
  `games/NAME/` for bot recordings.
- [Distillation](../docs/combine_policies.md) in `skills/` uses
  `validation_matrix.json` and `validation_matrix.part*.json` to select
  teachers and initial weights. `combined_test_comparison.json` combines
  existing test scores with `test_matrix_*.json` for missing comparisons
  on families 1, 4 and 16. `gate_headroom.json` estimates the best
  possible expert selection on validation. `defaults_check.json` records
  the unchanged default training behaviour.

## Neo jumps and other skills

Files in [`neo/`](neo/) record simulator experiments. A strict neo
completion requires the takeoff and target in order. Read the run tag
to distinguish a fresh test from an additional evaluation.

| Files | Contents |
| --- | --- |
| `course_eval.json`, `round3_eval.json`, `by_neo_count.json` | Whole-course policies on 210 held-out courses with a neo, validation comparisons and results by neo count. |
| `jump_eval_*.json`, `one_policy_comparison.json` | Advanced jumps at 16 angles and cross-evaluation across levels 0–5 and 6–8. |
| `demonstrations.json`, `demos_collection.txt`, `wide_takeoff_search.json` | 50,706 verified sequences, 12,800 used for training, and a separate search from wider takeoffs. |
| `neo_dagger_r1b.txt`, `neo_dagger_r2.txt`, `neo_dagger_r3.txt` | DAgger collection logs for the first three rounds. |
| `label_agreement.json`, `detector_check.json` | Label agreement before and after simplification, and the takeoff detector comparison. |
| `assist_validation.jsonl`, `assist_test.jsonl`, `assist_details/*.json` | Planner settings and outcomes by course and search. Rows marked `587c9b1` used batches of 32. |
| `skill_validation.jsonl`, `skill_test.jsonl`, `skill_details/*.json` | Learned skills without search. Each row identifies the checkpoint and hash. |
| [`slime_choice.json`](neo/slime_choice.json), [`water_choice.json`](neo/water_choice.json) | Selection from 92 slime and post candidates and 16 water candidates. |

| Course family | Validation | Test |
| --- | ---: | --- |
| Official neo, random neo, mixed | 2, 13, 15 | 1, 12, 14 |
| Single neo | 40 | 41, 49–51, 54 |
| Two neos | 52 | 53 |
| Slime, posts | 55, 57 | 56, 58 |
| Water | 100 | 101 |

## Bot recordings

[Game folders](games/) contain `courses.json`, `episodes.jsonl.gz`
(actions, positions, velocities and plans), `summary.md` and
`summary.json`. Live runs use a Minecraft Java 1.21.4 server and include
`server.log.gz`. Offline runs use the same JavaScript on prismarine-physics
without a server. The per-level summaries are `offline_summary.md`,
`live_summary.md`, `offline_summary_v1.md` and `live_summary_v1.md`.

| Folder names under `games/` | Recordings |
| --- | --- |
| `v2-live*`, `v2-offline*` | Final policy on 60 standard, 60 obstacle and four hand-built courses. Both bots finished 59, 57 and 3, matching simulation. |
| `live-final*`, `live-showcase`, `live2-*`, `recheck-*`, `final-*` | First policy and rechecks after the collision tolerance fix. The earlier showcase omitted the neo course. |
| `planner-live*`, `planner-offline*`, `v2-planner-*`, `v2-tuned-planner-*`, `noroute-*` | Greedy planning before and after tuning, and the learned policy without a course list. |
| `combined-stone-*`, `combined-obstacles-*` | Distilled policy on the same 120 held-out courses. |
| `neo-live-final`, `neo-offline-final`, `neo-assist-offline-all-brake` | Neo policy (11/31 in both modes) and planner with braking (25/31 offline) on [the neo courses](../configs/neo_live_courses.json). |
| `single41-*-policy`, `single41-*-planner`, `single41-*-planstart`, `single41-*-corner` | Policy, planner, planning before the first action and the 0.25-block corner check. |
| `single41-*-routeneo*`, `single41-*-skill*` | Learned router with planning, and single-neo skills with or without routing. |
| `two53-live-skill-t1`, `two53-offline-skill-t1`, `two53-live-skill-t1-router`, `two53-offline-skill-t1-router` | Two-neo skill on the first 64 test courses. Both modes completed 48 with the course list and 50 with routing. |
| `slime56-live-skill-sp3c`, `slime56-offline-skill-sp3c`, `water101-live-skill-w1-u300`, `water101-offline-skill-w1-u300` | Both modes completed 48/64 slime courses and 60/64 water courses. |
| `skill-replays-*-65`, `skill-replays-untrained-*`, `skill-replays-neo-network-*`, `skill-replays-neo-planner-*` | 65 showcase courses, eight courses on unseen shapes and 16 single-neo courses. Inputs are in `skill-replays-courses*.json`. |
| `skill-replays-live`, `skill-replays-offline` | Earlier series. The live run stopped after 14 episodes when a carpet broke and has no summary. |
| `film-*`, `progress-demo-games__*` | First-person recordings and the same courses replayed at successive training stages. |
| `offline-*`, `live-smoke`, `live-rainbow-test`, `viewer-test`, `neo-preview__bot`, `neo-full`, `cheat-check` | Early checks and preview recordings. |

The first 64 courses for the specialist trials are in
`single41-first64-courses.json`, `two53-first64-courses.json`,
`slime56-first64-courses.json` and `water101-first64-courses.json` under
`games/`. [The filmed neo course](../configs/neo_film_course.json)
also appears in the 31-course neo set.

## Reports, figures and replays

- [Report source](../docs/report_draft.md), [`report_draft.pdf`](report_draft.pdf)
  and [`report_draft.docx`](report_draft.docx). `audit_claims.json` records
  the 28 October audit of 829 claims across six documents. Of 111 flagged
  claims, 60 were confirmed wrong, 14 disputed and 37 cleared.
- `figures/` contains `training_main-s0.png`, `training_obstacles-ft.png`,
  `training__v1_unstable_main-s0.png`, `main_learning_curve.png`,
  `ablation_curves.png` and `jumps.png`.
- Open [`showcase.html`](showcase.html), [`learning.html`](learning.html)
  or [`overnight_plan.html`](overnight_plan.html) locally for the overview,
  training method and early experiment plan.

| Page | Recordings |
| --- | --- |
| [`real_replays.html`](real_replays.html) | 448 live episodes across eight sets, including failures and changes between policies. |
| [`replay_viewer.html`](replay_viewer.html) | 124 live recordings with the first policy. |
| [`progress.html`](progress.html), [`neo_preview.html`](neo_preview.html), [`theatre.html`](theatre.html) | Training stages, early neo attempts and ghost races. |
| [`skill_replays.html`](skill_replays.html), [`replays.html`](replays.html) | 210 recordings on 89 courses. The embedded page uses preview stills in `replays/` (`*.jpg`). |
| [`showcase_replays.html`](showcase_replays.html) | 45 offline recordings of the advanced and ice policies. The page embeds the data. Rebuilding requires the export at commit `6994797fa6d6f71e41172867e388ff00af940d96` or a copy of `exports/advanced-ice-replays/` via `--dir`. |

[`videos/`](videos/) holds 1080p MP4 files. `ghost_race_*.mp4` compares
ten offline snapshots of `progress-demo`. `real_minecraft_*.mp4` records
the live bot in first person. Suffixes identify the greedy planner
(`_no_course_list`), learned router (`_router`), final policy (`_final`)
and distilled network (`_one_network`). `replay_*.mp4` contains 3D views
of recorded neo, planner and no-route episodes.

## Training operations

`operations/` contains specialist comparisons (`g995-*-comparison.json`),
the queue state (`queue-state-20261029.json`), GPU records
(`full-gpu-transition-20261029.json`, `gpu-limit-*`) and
`extra-feasibility-reconciliation.json`.
