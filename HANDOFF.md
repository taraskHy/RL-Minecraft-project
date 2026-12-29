# Maintenance and experiment notes

See the [setup instructions](README.md), [method](docs/design.md),
[key findings](TEAM_STATUS.md) and [data index](results/DATA.md).

## 1. Repository workflow

- Work on a branch. Check the working tree and running jobs before starting
  experiments. Keep existing run IDs, results, recordings and checkpoints.
  Give each new policy a new filename and record its source checkpoint.
- Include the configuration, seed, logs and evaluation source with each result.
  Label simulator, offline JavaScript, Minecraft server and library comparisons
  separately. Run `python -m pytest tests -q` before merging.
- Training checkpoints and full logs stay in `runs/`. Git contains the released
  weights, exported policies, summaries and selected recordings in `results/`.
  The server and portable runtimes are local to `.local/`. Each machine needs
  its owner's Minecraft EULA acceptance before live play.

## 2. Policies

| Use | Files under `results/` |
| --- | --- |
| Standard and obstacle courses | `final_policy.pt` and `.json` from `obstacles-g995`, iteration 699 |
| Route selection from nearby blocks | `routing/router_policy.pt` paired with the final policy |
| Neo jumps learned from demonstrations | `neo_policy.pt` from `neo-dagger3` |
| Ordinary jumps plus specialists | `final_policy.pt` with `neo_skill.pt`, `slime_skill.pt`, `posts_skill.pt` or `water_skill.pt` |
| Four skill groups in one network | `combined_policy.pt` from `combined-distill`, iteration 899 |

The [results](results/README.md) identify the evaluation mode for each row.
The learned router chooses platforms. A skill chooses actions on part of a
course. The planner searches action sequences using simulator physics.

## 3. Evaluation and checkpoint selection

Course families fix the random streams independently of the training seed.
Use validation for selection. Keep later evaluations on previously examined
test sets labeled as additional tests. The original runs logged tests during
training. With `--test-once`, only the validation winner is tested at the end.

| Course set | Validation | Test | Selection or metric |
| --- | --- | --- | --- |
| Standard and obstacles | 2 and 5 | 1 and 4 | Fraction reaching the goal. Training uses family 0, stress tests use 3. |
| Ice in the four-group comparison | 17 | 16 | Basic courses with ice on 30% of platforms. |
| Level 5 follow-up | 46 and 47 | Validation only | 2,000 courses each, with and without obstacles. Compare the mean across seeds. |
| Single neo | 40 | 41, then 49–51 and 54 | 320 courses per set. A strict completion requires visiting the takeoff and target in order. |
| Two neos | 52 | 53 | Maximize strict completions among checkpoints with at least 280/320 on family 40. |
| Slime and posts | 55 and 57 | 56 and 58 | Maximize each validation count separately over the same 92 checkpoints. |
| Water | 100 | 101 | Best of 16 checkpoints on 288 validation courses. |

**Level 5.** Families 46 and 47 were defined after the first two fine-tunes
but before evaluating on those families. The three control runs retained
obstacle probability 0.3 and the adaptive curriculum. The two-point margin on
family 46 compared the combined changes to that control. The test results
did not establish that both changes were needed. See the
[control comparison](results/level5_control.json).

**Neo jumps.** The single-neo goal was 272 strict completions out of 320.
Ordinary platforms could be skipped. Requiring every platform would reduce
the planner's family 41 count from 276 to 271. Each set balances 32 wall
layouts across ten jump positions. The planner used all jumps, one retry,
14 braking ticks, a 48-tick retry horizon and three restarts. The learned
skill uses PPO on arrival states from separate training families 60–69 and
70–79, with planner labels for DAgger. Ties favor earlier checkpoints.
Version 3 scored 265/320 on its fresh test (family 51). Its four-set mean
also includes three additional tests. See [skill evaluations](results/neo/skill_test.jsonl).

**Other specialists.** Slime training stopped when the last round improved
by only two courses, below the five-course threshold. The target was 288/320.
The water target was 260/288 or ten below the planner if lower. See the
[slime and posts](results/neo/slime_choice.json) and
[water](results/neo/water_choice.json) selection records.

**Combined policy and gate.** Compare the unweighted mean of basic, ice,
advanced and extra validation rates. Replace a frozen expert only if its
replacement improves the slot's validation score. Keep the fine-tuned gate
only if its mean reaches the previous gate's. See the
[comparison](docs/combine_policies.md).

## 4. Known limitations

- The strict neo metric checks checkpoint order. A player can step back
  after touching the takeoff. A double neo around a longer wall is a different
  task from two separate single neos.
- The bot resolves horizontal collisions along x then z. The server resolves
  the larger component first. Near wall corners a discrepancy above 0.25
  blocks can cause a correction. The planner's `--corner-limit` checks
  velocity, while the server uses displacement. See [corner checks](results/corner_scan.json).
- Bot trials start after ten settling ticks. Use `--settle 10` for simulator
  comparisons. With `--plan-start 1`, planning includes the first action.
  For specialist checks, compare the first 64 courses offline before live play.
- The builder rejects unsupported blocks. The router cannot see shaped
  platforms. Use the course list on those builds.

## 5. Compatibility checks

Changes to these interfaces affect published comparisons. Keep experimental
behavior opt-in and rerun the corresponding checks.

| Interface | Invariant | Tests in `tests/` |
| --- | --- | --- |
| Simulator and `bridge/physics_patch.js` | Match prismarine-physics 1.11.1 in float64, including operand order and the shared 1e-7 collision tolerance. Exclude starts inside solid blocks. | `test_physics_parity.py`, `test_shapes.py`, `test_corner_slip.py`, `test_inside_block.py`, `test_water.py` |
| `parkour/env.py`, `parkour/model.py`, `bridge/policy.js` | Match observation layout, rewards, stall and fall rules, normalization and `parkour-policy-v1` export. Standard input has 255 values, water 355. | `test_bridge_parity.py`, `test_extended_obs.py`, `test_water.py` |
| Python and JavaScript planners | Match perceived platforms and route choices. | `test_planner.py` |
| Course generation and PPO defaults | Keep seed families, course order, difficulty tables and baseline settings stable. | `test_courses.py`, `test_heldout_fingerprints.py` |

Regenerate jump tables with `python -m parkour.feasibility`. Check collision boxes with
`node bridge/export_shapes.js --check`. Keep the bridge lockfile and verify
offline and live parity after dependency changes. The live bot needs decimal
teleports, direct yaw updates and removal of the server speed attribute each
tick. See the [physics notes](docs/design.md).

## 6. Training machine

The original Windows 11 machine used Python 3.12, PyTorch 2.11.0 with CUDA
12.8, an RTX 5080 (16 GB) and 24 logical CPU cores.

- Run a single `scripts/training_queue.py` with at most two trainers. Check
  `runs/training_queue_state.json` before restarting. Keep CPU usage at or
  below 85% on this machine using the original ten-core mask `0xC03C0F`.
  The live server and bot are exempt. Use CPU for CPU planner comparisons.
- Run `python scripts/gpu_watchdog.py --hot 65 --cool 58 --every 1` and
  `python scripts/keep_awake.py`. GPU jobs pause above 65 °C and resume
  below 58 °C. Real-time play is exempt. If the watchdog exits while jobs
  are suspended, use `python scripts/gpu_watchdog.py --resume-all`.
- `runs/training_control.json` controls new starts (`hold`) and checkpointed
  switches to reduced load (`gaming`). Gaming mode uses duty 0.9 and eight
  threads. The memory cap is separate. Normal training uses no cap.
  Resuming restores optimizer and checkpoint state but restarts the course pool.
- Set `auto_seeds` to `false` to stop after the listed jobs. The original
  queue used compact ice storage and 1,024 training courses. Its
  `small_memory` setting used 8,192 environments, 64 ticks and 32 minibatches.
  The final policy used 16,384
  environments, 32 ticks and eight minibatches. Both collect 524,288 ticks
  per update. Use the [run configurations](results/runs/) for exact recipes.

## 7. Reports

Run `python -m parkour.report` only with the full training archive. It rebuilds
`results/README.md`, copies logs and refreshes the snapshot below. On a
separate checkout, keep new experiment records in a separate results folder.
Update [the data index](results/DATA.md) when adding files.

`python scripts/report_docx.py --pdf` exports [the report](docs/report_draft.md)
to Word and PDF in `results/` and copies the [PDF](docs/report_draft.pdf)
beside the source. It uses Pandoc, python-docx, LibreOffice and pdftotext.
The body should be 8–20 pages excluding references.

## 8. Archived runs and games

`python -m parkour.handoff --check` checks the data and reports commits since
this file last changed. `python -m parkour.handoff` refreshes only the block
between the markers.

<!-- BEGIN AUTO-SNAPSHOT: written by `python -m parkour.handoff`; edits inside are overwritten -->

Generated on top of commit `6f31d2e` (2026-12-29 21:44, branch `cleanup/project-docs`): Explain why PPO fits parkour timing and parallel simulation

| Document | Last change | Commits since |
| --- | --- | --- |
| `HANDOFF.md` | updated together with this snapshot | 0 |
| `TEAM_STATUS.md` | `8185f1f` 2026-12-29 21:41 | 1 |
| `README.md` | updated together with this snapshot | 0 |
| `docs/design.md` | `0506e8a` 2026-12-29 21:26 | 5 |
| `docs/report_draft.md` | `6f31d2e` 2026-12-29 21:44 | 0 |
| `results/README.md` | `501d12c` 2026-12-29 21:25 | 6 |
| `results/DATA.md` | `501d12c` 2026-12-29 21:25 | 6 |

<!-- snapshot data: compared by `python -m parkour.handoff --check` -->

### Shipped policies

Simulator, held-out test sets (1,200 courses each), checkpoint picked on the validation family.

| File | Checkpoint | Iteration | Validation | Test, standard | Test, obstacles |
| --- | --- | --- | --- | --- | --- |
| `results/final_policy.pt` / `.json` | `runs/obstacles-g995/checkpoints/best.pt` | 699 | 97.6 | 98.4 | 95.2 |
| `results/final_policy_v1.pt` / `.json` | `runs/obstacles-ft/checkpoints/best.pt` | 999 | 96.6 | 97.1 | 93.6 |

### Training runs (`results/runs/*/summary.json`)

Simulator, held-out test set. "Picked" is the validation-selected checkpoint (`best.pt`); runs without one predate validation selection. Standard runs cover levels 0-5; advanced/neo runs add levels 6-8, while extra runs add their configured extra levels. Check each run's config: overall scores from different course sets are not comparable. Common levels 0-5 use the same courses.

| Run | Last iteration | Game ticks (B) | Picked: iteration | validation | test | Last: test | Last: obstacles |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `advanced-ft` | 799 | 0.42 | 699 | 69.2 | 71.2 | 70.9 | 67.6 |
| `advanced-ft2` | 299 | 0.16 | 249 | 81.6 | 83.0 | 82.8 | 78.6 |
| `advanced-ft3` | 599 | 0.31 | 499 | 82.7 | 83.6 | 83.5 | 80.6 |
| `combined-distill` | 999 | 0.52 | 899 | 87.0 | 90.0 | - | - |
| `combined-union` | 999 | 0.52 | 799 | 84.7 | 88.7 | - | - |
| `final-v2` | 499 | 0.26 | 499 | 89.6 | 88.5 | 88.5 | 88.1 |
| `full-s1` | 999 | 0.52 | - | - | - | 94.2 | - |
| `full-s2` | 999 | 0.52 | 949 | 93.0 | 93.1 | 91.9 | - |
| `g995-adv` | 999 | 0.52 | 99 | 81.8 | 82.3 | - | - |
| `g995-extra` | 999 | 0.52 | 849 | 90.7 | 91.2 | - | - |
| `g995-ice` | 999 | 0.52 | 449 | 97.3 | 97.5 | - | - |
| `g995-ice-s1` | 999 | 0.52 | 949 | 97.7 | 97.2 | - | - |
| `g995-ice-s10` | 999 | 0.52 | 149 | 96.4 | 97.2 | - | - |
| `g995-ice-s11` | 999 | 0.52 | 649 | 97.8 | 97.9 | - | - |
| `g995-ice-s12` | 999 | 0.52 | 249 | 97.2 | 96.8 | - | - |
| `g995-ice-s13` | 999 | 0.52 | 699 | 96.4 | 98.3 | - | - |
| `g995-ice-s14` | 999 | 0.52 | 149 | 96.5 | 96.8 | - | - |
| `g995-ice-s15` | 999 | 0.52 | 199 | 97.4 | 98.2 | - | - |
| `g995-ice-s16` | 999 | 0.52 | 149 | 96.9 | 97.2 | - | - |
| `g995-ice-s17` | 999 | 0.52 | 549 | 96.8 | 97.8 | - | - |
| `g995-ice-s18` | 999 | 0.52 | 49 | 97.2 | 96.4 | - | - |
| `g995-ice-s19` | 999 | 0.52 | 349 | 96.8 | 97.2 | - | - |
| `g995-ice-s2` | 999 | 0.52 | 749 | 96.9 | 97.4 | - | - |
| `g995-ice-s3` | 999 | 0.52 | 249 | 96.8 | 97.4 | - | - |
| `g995-ice-s4` | 999 | 0.52 | 449 | 97.0 | 97.2 | - | - |
| `g995-ice-s5` | 999 | 0.52 | 99 | 97.0 | 98.5 | - | - |
| `g995-ice-s6` | 999 | 0.52 | 499 | 97.2 | 97.7 | - | - |
| `g995-ice-s7` | 999 | 0.52 | 749 | 97.0 | 96.7 | - | - |
| `g995-ice-s8` | 999 | 0.52 | 199 | 96.8 | 97.3 | - | - |
| `g995-ice-s9` | 999 | 0.52 | 149 | 96.8 | 97.3 | - | - |
| `gate-r1` | 149 | 0.08 | 99 | 87.8 | 86.8 | - | - |
| `gate-r1-swap1` | 37 | 0.02 | 31 | 87.4 | - | - | - |
| `gate-smoke-1024` | 5 | 0.00 | 5 | 81.7 | - | - | - |
| `gate-smoke-8192` | 4 | 0.00 | 4 | 84.4 | - | - | - |
| `gate-smoke-fix-8192` | 5 | 0.00 | 2 | 84.4 | - | - | - |
| `hp-ent0.001` | 999 | 0.52 | 999 | 94.3 | 94.1 | 94.1 | - |
| `hp-ent0.02` | 999 | 0.52 | 549 | 91.7 | 92.2 | 91.5 | - |
| `hp-envs4096` | 3999 | 0.52 | 3599 | 93.7 | 94.2 | 92.0 | - |
| `hp-gamma0.98` | 999 | 0.52 | 449 | 90.5 | 90.4 | 90.4 | - |
| `hp-gamma0.995` | 999 | 0.52 | 749 | 95.7 | 94.3 | 95.0 | - |
| `hp-gamma0.995-s1` | 999 | 0.52 | 949 | 95.8 | 95.9 | 94.9 | - |
| `hp-gamma0.995-s2` | 999 | 0.52 | 799 | 95.7 | 96.0 | 95.6 | - |
| `hp-kl0.005` | 999 | 0.52 | 849 | 91.7 | 91.7 | 90.8 | - |
| `hp-kl0.02` | 999 | 0.52 | 899 | 92.7 | 92.2 | 91.8 | - |
| `hp-net-large` | 999 | 0.52 | 649 | 94.5 | 95.3 | 95.4 | - |
| `hp-net-small` | 999 | 0.52 | 999 | 92.5 | 91.3 | 91.3 | - |
| `l5-ctrl` | 999 | 0.52 | 249 | 97.3 | 97.8 | - | - |
| `l5-ctrl-s1` | 999 | 0.52 | 299 | 97.6 | 98.0 | - | - |
| `l5-ctrl-s2` | 999 | 0.52 | 249 | 97.3 | 97.9 | - | - |
| `l5-obs05` | 999 | 0.52 | 999 | 97.9 | 98.2 | - | - |
| `l5-obs05-s1` | 999 | 0.52 | 49 | 97.0 | 98.1 | - | - |
| `l5-obs05-s2` | 999 | 0.52 | 99 | 97.6 | 97.8 | - | - |
| `l5-obs05-w3` | 999 | 0.52 | 249 | 98.2 | 98.3 | - | - |
| `l5-obs05-w3-s1` | 999 | 0.52 | 99 | 98.1 | 98.4 | - | - |
| `l5-obs05-w3-s2` | 999 | 0.52 | 49 | 98.0 | 98.5 | - | - |
| `l5-w3` | 999 | 0.52 | 699 | 97.3 | 96.6 | - | - |
| `l5-w3-s1` | 999 | 0.52 | 199 | 97.8 | 98.2 | - | - |
| `main-g995` | 2999 | 1.57 | 2799 | 98.7 | 97.9 | 96.2 | - |
| `main-s0` | 2999 | 1.57 | - | - | - | 95.5 | - |
| `neo-bc` | 799 | 0.42 | 699 | 86.1 | 85.7 | 86.5 | 83.1 |
| `neo-combined-r1` | 499 | 0.26 | 49 | 86.7 | 90.1 | - | - |
| `neo-dagger` | 499 | 0.26 | 149 | 86.1 | 85.9 | 85.1 | 82.3 |
| `neo-dagger-collapsed` | 499 | 0.26 | 499 | 57.3 | 58.9 | 58.9 | 56.8 |
| `neo-dagger2` | 499 | 0.26 | 299 | 86.2 | 86.7 | 87.3 | 83.3 |
| `neo-dagger3` | 499 | 0.26 | 449 | 85.7 | 86.4 | 87.1 | 84.4 |
| `neo-dagger4` | 499 | 0.26 | 199 | 85.2 | 86.1 | - | - |
| `neo-skill-a1` | 499 | 0.26 | 499 | 94.2 | - | - | - |
| `neo-skill-a2` | 499 | 0.26 | 499 | 94.2 | - | - | - |
| `neo-skill-a3` | 499 | 0.26 | 499 | 92.8 | - | - | - |
| `neo-skill-a4` | 499 | 0.26 | 499 | 94.5 | - | - | - |
| `neo-skill-a5` | 499 | 0.26 | 499 | 93.3 | - | - | - |
| `neo-skill-d1` | 499 | 0.26 | 499 | 89.8 | 91.5 | - | - |
| `neo-skill-d2` | 499 | 0.26 | 499 | 91.3 | 89.4 | - | - |
| `neo-skill-d3` | 499 | 0.26 | 499 | 89.0 | 88.9 | - | - |
| `neo-skill-d4` | 499 | 0.26 | 499 | 88.8 | 88.2 | - | - |
| `neo-skill-t1` | 499 | 0.26 | 499 | 87.7 | 89.4 | - | - |
| `neo-skill-t2` | 499 | 0.26 | 499 | 89.0 | 88.9 | - | - |
| `neo-stall` | 999 | 0.52 | 749 | 84.7 | 84.7 | 84.8 | 82.3 |
| `nofall-s0` | 999 | 0.52 | 949 | 93.7 | 91.8 | 91.2 | - |
| `nofall-s1` | 999 | 0.52 | 649 | 90.5 | 90.8 | 90.9 | - |
| `nofall-s2` | 999 | 0.52 | 799 | 91.2 | 90.2 | 90.5 | - |
| `nolanding-s0` | 999 | 0.52 | 599 | 91.7 | 89.8 | 90.0 | - |
| `nolanding-s1` | 999 | 0.52 | 799 | 95.3 | 94.6 | 94.2 | - |
| `nolanding-s2` | 999 | 0.52 | 849 | 92.5 | 90.4 | 91.0 | - |
| `noroute-s0` | 999 | 0.52 | 949 | 86.2 | 82.5 | 83.6 | - |
| `noroute-s1` | 999 | 0.52 | 799 | 83.3 | 80.2 | 83.2 | - |
| `noroute-s2` | 999 | 0.52 | 999 | 83.3 | 80.6 | 80.6 | - |
| `noroute-v2` | 2999 | 1.57 | 2849 | 83.2 | 85.4 | 85.0 | 73.4 |
| `obstacles-ft` | 999 | 0.52 | 999 | 96.6 | 97.1 | 97.1 | 93.6 |
| `obstacles-g995` | 999 | 0.52 | 699 | 97.6 | 98.4 | 97.5 | 94.7 |
| `progress-demo` | 399 | 0.21 | 324 | 89.5 | 89.8 | 91.0 | - |
| `skills-hh-ft` | 499 | 0.26 | 399 | 86.4 | 89.4 | - | - |
| `slime-skill-s1` | 499 | 0.26 | 499 | 26.2 | 25.5 | - | - |
| `slime-skill-s2` | 499 | 0.26 | 499 | 13.5 | 13.9 | - | - |
| `slime-skill-sl2` | 299 | 0.16 | 299 | 26.0 | 26.4 | - | - |
| `slime-skill-sp2` | 299 | 0.16 | 299 | 53.8 | 54.6 | - | - |
| `slime-skill-sp3` | 299 | 0.16 | 299 | 49.7 | 51.4 | - | - |
| `slime-skill-sp3b` | 299 | 0.16 | 299 | 49.8 | 51.4 | - | - |
| `slime-skill-sp3c` | 299 | 0.16 | 299 | 50.3 | 52.7 | - | - |
| `slime-skill-sp3d` | 299 | 0.16 | 299 | 48.3 | 51.2 | - | - |
| `sparse-s0` | 999 | 0.52 | - | - | - | 95.1 | - |
| `sparse-s1` | 999 | 0.52 | 749 | 93.5 | 93.2 | 91.5 | - |
| `sparse-s2` | 999 | 0.52 | 799 | 94.7 | 94.4 | 94.1 | - |
| `uniform-s0` | 999 | 0.52 | 599 | 95.3 | 94.8 | 95.0 | - |
| `uniform-s1` | 999 | 0.52 | 899 | 93.5 | 92.9 | 93.0 | - |
| `uniform-s2` | 999 | 0.52 | 949 | 94.2 | 92.8 | 93.9 | - |
| `water-skill-w1` | 399 | 0.21 | 399 | 90.0 | 88.2 | - | - |
| `water-skill-w2` | 399 | 0.21 | 399 | 89.5 | 90.8 | - | - |

### Games played by the bot (`results/games/*/summary.json`)

| Folder | Where | Checkpoint | Completed | Simulator, same courses | Same outcome |
| --- | --- | --- | --- | --- | --- |
| `cheat-check` | offline (prismarine-physics, no server) | `runs/neo-ck.pt` | 0/1 | 0.0 | 100.0 |
| `combined-obstacles-live` | live (Minecraft 1.21.4 server) | `results/combined_policy.pt` | 59/60 | 98.3 | 100.0 |
| `combined-obstacles-offline` | offline (prismarine-physics, no server) | `results/combined_policy.pt` | 59/60 | 98.3 | 100.0 |
| `combined-stone-live` | live (Minecraft 1.21.4 server) | `results/combined_policy.pt` | 59/60 | 98.3 | 100.0 |
| `combined-stone-offline` | offline (prismarine-physics, no server) | `results/combined_policy.pt` | 59/60 | 98.3 | 100.0 |
| `film-head-hitter-0-1031-052319` | live (Minecraft 1.21.4 server) | `results/combined_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-ice-run-up-0-1031-052408` | live (Minecraft 1.21.4 server) | `results/combined_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-ladder-2-1031-052455` | live (Minecraft 1.21.4 server) | `results/combined_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-neo_level7-1028-112702` | live (Minecraft 1.21.4 server) | `runs/neo-dagger3/checkpoints/best.pt` | 1/1 | 100.0 | 100.0 |
| `film-one_neo_level7-1031-033439` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-slime-0-1031-052528` | live (Minecraft 1.21.4 server) | `results/combined_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-sprint-1028-014252` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-sprint-1028-024939` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-sprint-1031-033315` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-sprint-1031-052142` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-stairs-1028-014205` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-stairs-1028-024852` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-stairs-1031-033230` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-stairs-1031-052104` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-tour-1028-014014` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-tour-1028-014119` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-tour-1028-024805` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-tour-1031-033109` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `film-tour-1031-052024` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `final-offline` | offline (prismarine-physics, no server) | `runs/obstacles-ft/checkpoints/best.pt` | 59/60 | 98.3 | 100.0 |
| `final-offline-obstacles` | offline (prismarine-physics, no server) | `runs/obstacles-ft/checkpoints/best.pt` | 58/60 | 96.7 | 100.0 |
| `final-showcase` | offline (prismarine-physics, no server) | `runs/obstacles-ft/checkpoints/best.pt` | 3/3 | 100.0 | 100.0 |
| `live-final` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 59/60 | 98.3 | 100.0 |
| `live-final-obstacles` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 58/60 | 96.7 | 100.0 |
| `live-rainbow-test` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 3/4 | 75.0 | 100.0 |
| `live-showcase` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 3/3 | 100.0 | 100.0 |
| `live-smoke` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 6/6 | 100.0 | 100.0 |
| `live2-final` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 59/60 | 98.3 | 100.0 |
| `live2-obstacles` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 58/60 | 96.7 | 100.0 |
| `live2-showcase` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 3/4 | 75.0 | 100.0 |
| `neo-assist-offline-all-brake` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 25/31 | 80.6 | 100.0 |
| `neo-full` | offline (prismarine-physics, no server) | `runs/neo-ck.pt` | 1/31 | 3.2 | 100.0 |
| `neo-live-final` | live (Minecraft 1.21.4 server) | `runs/neo-dagger3/checkpoints/best.pt` | 11/31 | 35.5 | 100.0 |
| `neo-offline-final` | offline (prismarine-physics, no server) | `runs/neo-dagger3/checkpoints/best.pt` | 11/31 | 35.5 | 100.0 |
| `neo-preview__bot` | offline (prismarine-physics, no server) | `runs/advanced-preview.pt` | 0/13 | 0.0 | 100.0 |
| `noroute-live` | live (Minecraft 1.21.4 server) | `runs/noroute-v2/checkpoints/best.pt` | 55/60 | 91.7 | 100.0 |
| `noroute-live-obstacles` | live (Minecraft 1.21.4 server) | `runs/noroute-v2/checkpoints/best.pt` | 37/60 | 61.7 | 100.0 |
| `noroute-offline` | offline (prismarine-physics, no server) | `runs/noroute-v2/checkpoints/best.pt` | 55/60 | 91.7 | 100.0 |
| `noroute-offline-obstacles` | offline (prismarine-physics, no server) | `runs/noroute-v2/checkpoints/best.pt` | 37/60 | 61.7 | 100.0 |
| `offline-final` | offline (prismarine-physics, no server) | `runs/main-s0/checkpoints/latest.pt` | 58/60 | 96.7 | 100.0 |
| `offline-showcase` | offline (prismarine-physics, no server) | `runs/main-s0/checkpoints/best.pt` | 3/3 | 100.0 | 100.0 |
| `offline-showcase-final` | offline (prismarine-physics, no server) | `runs/main-s0/checkpoints/latest.pt` | 3/3 | 100.0 | 100.0 |
| `offline-test` | offline (prismarine-physics, no server) | `runs/main-s0/checkpoints/best.pt` | 28/30 | 93.3 | 100.0 |
| `planner-live` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 52/60 | 86.7 | 100.0 |
| `planner-live-obstacles` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 53/60 | 88.3 | 100.0 |
| `planner-offline` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 52/60 | 86.7 | 100.0 |
| `planner-offline-obstacles` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 53/60 | 88.3 | 100.0 |
| `progress-demo-games__live_00000` | live (Minecraft 1.21.4 server) | `runs/progress-demo/checkpoints/updates_00000.pt` | 0/3 | 0.0 | 100.0 |
| `progress-demo-games__live_00010` | live (Minecraft 1.21.4 server) | `runs/progress-demo/checkpoints/updates_00010.pt` | 0/3 | 0.0 | 100.0 |
| `progress-demo-games__live_00050` | live (Minecraft 1.21.4 server) | `runs/progress-demo/checkpoints/updates_00050.pt` | 3/3 | 100.0 | 100.0 |
| `progress-demo-games__live_00400` | live (Minecraft 1.21.4 server) | `runs/progress-demo/checkpoints/updates_00400.pt` | 3/3 | 100.0 | 100.0 |
| `progress-demo-games__offline_00000` | offline (prismarine-physics, no server) | `runs/progress-demo/checkpoints/updates_00000.pt` | 0/7 | 0.0 | 100.0 |
| `progress-demo-games__offline_00002` | offline (prismarine-physics, no server) | `runs/progress-demo/checkpoints/updates_00002.pt` | 0/7 | 0.0 | 100.0 |
| `progress-demo-games__offline_00005` | offline (prismarine-physics, no server) | `runs/progress-demo/checkpoints/updates_00005.pt` | 0/7 | 0.0 | 100.0 |
| `progress-demo-games__offline_00010` | offline (prismarine-physics, no server) | `runs/progress-demo/checkpoints/updates_00010.pt` | 0/7 | 0.0 | 100.0 |
| `progress-demo-games__offline_00020` | offline (prismarine-physics, no server) | `runs/progress-demo/checkpoints/updates_00020.pt` | 1/7 | 14.3 | 100.0 |
| `progress-demo-games__offline_00035` | offline (prismarine-physics, no server) | `runs/progress-demo/checkpoints/updates_00035.pt` | 6/7 | 85.7 | 100.0 |
| `progress-demo-games__offline_00050` | offline (prismarine-physics, no server) | `runs/progress-demo/checkpoints/updates_00050.pt` | 6/7 | 85.7 | 100.0 |
| `progress-demo-games__offline_00100` | offline (prismarine-physics, no server) | `runs/progress-demo/checkpoints/updates_00100.pt` | 6/7 | 85.7 | 100.0 |
| `progress-demo-games__offline_00200` | offline (prismarine-physics, no server) | `runs/progress-demo/checkpoints/updates_00200.pt` | 6/7 | 85.7 | 100.0 |
| `progress-demo-games__offline_00400` | offline (prismarine-physics, no server) | `runs/progress-demo/checkpoints/updates_00400.pt` | 6/7 | 85.7 | 100.0 |
| `recheck-obs` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 58/60 | 96.7 | 100.0 |
| `recheck-show` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 3/4 | 75.0 | 100.0 |
| `recheck-std` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 59/60 | 98.3 | 100.0 |
| `single41-live-corner` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 55/64 | 85.9 | 100.0 |
| `single41-live-planner` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 58/64 | 90.6 | 100.0 |
| `single41-live-planstart` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 54/64 | 85.9 | 98.4 |
| `single41-live-policy` | live (Minecraft 1.21.4 server) | `runs/neo-dagger4/checkpoints/updates_00250.pt` | 26/64 | 40.6 | 100.0 |
| `single41-live-routeneo` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 52/64 | 81.2 | 100.0 |
| `single41-live-routeneo-D` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 59/64 | 92.2 | 100.0 |
| `single41-live-skill` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 50/64 | 79.7 | 98.4 |
| `single41-live-skill-d2` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 59/64 | 92.2 | 100.0 |
| `single41-live-skill-d2-router` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 55/64 | 85.9 | 100.0 |
| `single41-live-skill-d4` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 55/64 | 85.9 | 100.0 |
| `single41-live-skill-d4-router` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 54/64 | 85.9 | 98.4 |
| `single41-live-skill-router` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 51/64 | 81.2 | 98.4 |
| `single41-offline-corner` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 55/64 | 85.9 | 100.0 |
| `single41-offline-planner` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 58/64 | 90.6 | 100.0 |
| `single41-offline-planstart` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 55/64 | 85.9 | 100.0 |
| `single41-offline-policy` | offline (prismarine-physics, no server) | `runs/neo-dagger4/checkpoints/updates_00250.pt` | 26/64 | 40.6 | 100.0 |
| `single41-offline-routeneo` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 52/64 | 81.2 | 100.0 |
| `single41-offline-routeneo-D` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 59/64 | 92.2 | 100.0 |
| `single41-offline-skill` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 51/64 | 79.7 | 100.0 |
| `single41-offline-skill-d2` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 59/64 | 92.2 | 100.0 |
| `single41-offline-skill-d2-router` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 55/64 | 85.9 | 100.0 |
| `single41-offline-skill-d4` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 55/64 | 85.9 | 100.0 |
| `single41-offline-skill-d4-router` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 55/64 | 85.9 | 100.0 |
| `single41-offline-skill-router` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 52/64 | 81.2 | 100.0 |
| `skill-replays-live-65` | live (Minecraft 1.21.4 server) | `results/combined_policy.pt` | 59/65 | 90.8 | 100.0 |
| `skill-replays-neo-network-live` | live (Minecraft 1.21.4 server) | `results/combined_policy.pt` | 7/16 | 43.8 | 100.0 |
| `skill-replays-neo-network-offline` | offline (prismarine-physics, no server) | `results/combined_policy.pt` | 7/16 | 43.8 | 100.0 |
| `skill-replays-neo-planner-live` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 13/16 | 81.2 | 100.0 |
| `skill-replays-neo-planner-offline` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 13/16 | 81.2 | 100.0 |
| `skill-replays-offline` | offline (prismarine-physics, no server) | `results/combined_policy.pt` | 40/45 | 88.9 | 100.0 |
| `skill-replays-offline-65` | offline (prismarine-physics, no server) | `results/combined_policy.pt` | 59/65 | 90.8 | 100.0 |
| `skill-replays-untrained-live` | live (Minecraft 1.21.4 server) | `results/combined_policy.pt` | 6/8 | 75.0 | 100.0 |
| `skill-replays-untrained-offline` | offline (prismarine-physics, no server) | `results/combined_policy.pt` | 6/8 | 75.0 | 100.0 |
| `slime56-live-skill-sp3c` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 48/64 | 75.0 | 100.0 |
| `slime56-offline-skill-sp3c` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 48/64 | 75.0 | 100.0 |
| `two53-live-skill-t1` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 48/64 | 75.0 | 100.0 |
| `two53-live-skill-t1-router` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 50/64 | 78.1 | 100.0 |
| `two53-offline-skill-t1` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 48/64 | 75.0 | 100.0 |
| `two53-offline-skill-t1-router` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 50/64 | 78.1 | 100.0 |
| `v2-live` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 59/60 | 98.3 | 100.0 |
| `v2-live-obstacles` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 57/60 | 95.0 | 100.0 |
| `v2-live-showcase` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 3/4 | 75.0 | 100.0 |
| `v2-offline` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 59/60 | 98.3 | 100.0 |
| `v2-offline-obstacles` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 57/60 | 95.0 | 100.0 |
| `v2-offline-showcase` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 3/4 | 75.0 | 100.0 |
| `v2-planner-live` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 50/60 | 83.3 | 100.0 |
| `v2-planner-live-obstacles` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 55/60 | 91.7 | 100.0 |
| `v2-planner-offline` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 50/60 | 83.3 | 100.0 |
| `v2-planner-offline-obstacles` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 55/60 | 91.7 | 100.0 |
| `v2-tuned-planner-live` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 51/60 | 85.0 | 100.0 |
| `v2-tuned-planner-live-obstacles` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 56/60 | 93.3 | 100.0 |
| `v2-tuned-planner-offline` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 51/60 | 85.0 | 100.0 |
| `v2-tuned-planner-offline-obstacles` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 56/60 | 93.3 | 100.0 |
| `viewer-test` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 1/1 | 100.0 | 100.0 |
| `water101-live-skill-w1-u300` | live (Minecraft 1.21.4 server) | `results/final_policy.pt` | 60/64 | 93.8 | 100.0 |
| `water101-offline-skill-w1-u300` | offline (prismarine-physics, no server) | `results/final_policy.pt` | 60/64 | 93.8 | 100.0 |

### In `results/` but not yet in `results/DATA.md`

Nothing: the data index names everything.

<!-- END AUTO-SNAPSHOT -->
