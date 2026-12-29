# Course extensions and jump planning

The base courses use stone platforms. Extra jump types and materials are
opt-in. [Fingerprint tests](../tests/test_heldout_fingerprints.py) check
that the held-out courses stay fixed. The [design](design.md) describes
the default physics, observations and rewards.

## Blocks and jump types

`python -m parkour.feasibility --extra` builds the extra jump tables.
`load_levels(extra=True)` adds levels 6–11, or 9–14 with advanced levels
enabled. Composite jumps end on stone so the next jump starts under
the conditions used in the feasibility study.

- **Head hitters.** A two-block roof over the runway caps the rise at
  0.2 blocks. The jump stays level or drops. The roof may extend over the
  gap but stops before the landing. The scan flags a ceiling two or three
  rows above the feet without distinguishing heights. Roofs count toward
  the 256 obstacle cells per course.
- **Ice.** Runways use slipperiness 0.98. A pool that may receive icy
  courses needs a friction grid from the start.
- **Shapes.** [Collision boxes](../configs/block_shapes.json) determine
  landing areas and heights in Python and JavaScript. Fences and walls
  use isolated posts because neighbours change their shapes. The greedy
  route planner rejects shaped platforms.
- **Slime.** A vertical collision reverses vertical speed. Plan the
  approach, bounce and exit together because the impact determines how
  high the bot can reach.
- **Ladders.** The bot climbs at 0.2 blocks per tick by jumping or
  pushing against a wall. Vines have physics support only. In
  prismarine-physics for 1.21, trapdoors above ladders are not climbable
  and soul sand and honey do not slow movement.
- **Water.** The optional water grid and `--water-obs` add swimming
  physics and 100 observation values, including the local surface scan.

Across 60,000 random ticks per material, the simulator differed from
prismarine-physics by about 1.4e-14 blocks or less for
[ice](../results/physics_parity_ice.json),
[shapes](../results/physics_parity_shapes.json),
[slime](../results/physics_parity_slime.json) and
[climbing](../results/physics_parity_climb.json).
[Extra course previews](../results/extra/) measure the final policy
without fine-tuning. `scripts/extra_preview.py --level NAME` runs one kind.

## Planning a jump

A neo requires jumping around the end of a wall. [The planner](../parkour/neo_assist.py)
uses a seeded cross-entropy search from the bot's current state.
`--jumps advanced` also plans wide jumps and run-ups. `--jumps all`
plans every jump. Minimum takeoff and retry horizons are 80 ticks for
slime, 64 for ladders and 160 for water.

`specs_from_keys` reconstructs runways and exits in hand-built course
files. With `parkour.live --assist`, [the bot](../bridge/assist.js)
checks the planned landing against its own physics before executing it.
The bot needs a course list or learned router for this mode.

[CPU simulator validation](../results/neo/assist_validation.jsonl) used
`results/final_policy.pt`. Official courses contain a neo at levels 6–8.
Random courses mix ordinary jumps with neos and can contain none.

| Planner | Official, family 2 | Random, family 13 |
| --- | ---: | ---: |
| Policy alone | 0/218 | 27/200 |
| All jumps, brake and retry | 147/218 | 119/200 |
| Also plan from the preceding platform | 157/218 | 135/200 |

The last setting passed [332 of 392 neos reached](../results/neo/assist_details/random13_all_brake_approach.json)
on random courses. On official courses, advanced planning completed
124/218 with batch size 1 and no policy prior, 119/218 with batch size
32 and 111/218 with batch size 1 and prior 0.5. The
[offline bot](../results/games/neo-assist-offline-all-brake/summary.json)
completed 25/31 with braking and one retry, without approach planning.

Reproduce the random validation setting from the repository root.

```sh
python -m parkour.neo_assist --checkpoint results/final_policy.pt --device cpu --set random --family 13 --jumps all --retries 1 --brake 14 --retry-horizon 48 --approach 48 --prior 0 --batch 1 --out runs/random13.jsonl
```

For resumable evaluation, add `--name NAME --parts N --jobs J` with
`--batch 1`. Each part checks the checkpoint and course hashes before reuse.
Choose settings on validation and reserve families 1 (official),
12 (random) and 14 (mixed, validation 15) for testing.
`scripts/neo_pipeline.py` uses the planner as a DAgger expert on
training courses and keeps rounds that improve on family 2.

## Specialist training

[Queue jobs](../configs/training_queue.json) used validation families
2 and 5 for selection. The simulator tests below use families 1 and 4.
The ice runs included ice during training. Their standard and obstacle
tests use stone.

| Run | Levels | Iteration | Validation | Standard test | Obstacle test |
| --- | --- | ---: | ---: | ---: | ---: |
| [g995-adv](../results/operations/g995-initial-comparison.json) | 0–8 | 99 | 81.78% | 82.28% | 78.72% |
| [g995-ice](../results/operations/g995-initial-comparison.json) | 0–5 | 449 | 97.33% | 97.50% | 94.50% |
| [g995-ice-s1](../results/operations/g995-ice-s1-comparison.json) | 0–5 | 949 | 97.67% | 97.25% | 95.42% |
| [g995-extra](../results/operations/g995-extra-comparison.json) | 0–11 | 849 | 90.71% | 91.21% | 89.33% |

[Combined training](combine_policies.md) compares policies on the same
courses and includes a separate ice evaluation.

The training queue uses two GPU slots. [The watchdog](../scripts/gpu_watchdog.py)
pauses training above 65 °C and resumes below 58 °C. Optional controls
include `--pause-while PROGRAM` on the watchdog and `--gpu-mem-fraction`,
`--gpu-duty` and `--threads` on the trainer.
