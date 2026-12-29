# Routing around walls

A neo is a jump around a wall. The default [learned router](../routing/README.md)
rejects landings when a block obstructs the straight path. Keeping those
landings and searching for a way around the wall let the bot complete
**252 of 320** single-neo test courses in the CPU simulator. An additional
test with earlier planning reached **280 of 320** on the same courses.

## How it works

[RouteConfig](../../parkour/route_env.py) controls blocked paths. `drop`
excludes them, `keep` makes them selectable and `plan` adds a search when
the router chooses a path through a wall, pillar or beam. Another visible
platform in the way does not trigger a search.

The [planner](../../parkour/route_neo.py) starts from the bot's current
state and targets the router's chosen platform. It uses the course data
to identify the two platforms and score the episode. Course order stays
hidden from the router. `prior` and `approach` require the course list
and are disabled. If the search fails, the bot tries to brake and retry.
The [jumper](../final_policy.pt) takes over if no search finds a landing.

`plan_on` continues planning after each successful planned landing.
`plan_ahead` also plans the current jump if either of the router's next
two jumps crosses a wall. These jumps use the same search settings as a neo.

## Selection on family 40

[Validation runs](validation.jsonl) · [Per-course records](details/) ·
[Failure breakdown](breakdown.json)

The router and jumper stayed frozen. Each CPU simulation used one episode
per course, argmax actions, zero settling ticks, the `local` fall rule, a
200-tick stall limit and a 4,000-tick timeout. The strict score counts
only finishes that visit the neo takeoff and landing in order (`neo_done`).

| Setting | Change | Seed 0 | Seed 1 | Seed 2 | Mean out of 320 |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Search at a wall, 1,024 samples and 25 iterations | 241 | 238 | 238 | 239.0 |
| B | A with 4,096 samples and 40 iterations for neos | 243 | 243 | 240 | 242.0 |
| C | A with `plan_on` | 255 | 257 | 251 | 254.3 |
| D | C with `plan_ahead` | 278 | 282 | 273 | 277.7 |

The rules were set before each full evaluation. Small development checks
had already used some validation courses. An earlier trigger also planned
jumps past platforms. Its runs (`single40-A-s0`, `route2-A-s0` and
`route5-A-s0`) were excluded and selection restarted with the wall trigger.

1. A and B differed by fewer than 10 courses at seed 0, so both ran two
   more seeds. B needed a mean gain of at least four. It gained three
   and used about four times as much search time.
2. C gained 15.3 courses over A, clearing the same threshold. At seed 0,
   failures after the neo dropped from 24 to 10.
3. After C's test, D gained 23.3 courses over C on validation. At seed 0,
   failures before the neo dropped from 15 to 7 and failures at it from
   36 to 23. D qualified for a separate, later test.

The [course-list planner](../neo/assist_validation.jsonl) scored 286
and 276 at seeds 0 and 1.

## Test on family 41

Each setting ran once at seed 0. C is the original test. D reused the
same test set after the additional validation experiment. The finish
column includes courses that bypassed the neo.

| CPU simulator | Strict score | All finishes | Failed before / at / after neo | Failed after bypass |
| --- | ---: | ---: | ---: | ---: |
| [C, original test](details/single41-wall-C-s0.json.gz) | 252/320 (78.75%) | 254 | 17 / 39 / 8 | 2 |
| [D, additional test](details/single41-wall-D-s0.json.gz) | 280/320 (87.50%) | 282 | 6 / 23 / 7 | 2 |
| [Course-list planner](../neo/assist_test.jsonl) | 276/320 (86.25%) | 277 | 28 at the neo, 15 elsewhere | Not reported |

In both [test runs](test.jsonl), every failure at the neo was a search
that found no landing. Every executed plan landed as predicted (1,344
for C and 1,957 for D).

## Other validation checks

On 1,800 courses per family, [C](ordinary.json) and [D](ordinary-D.json)
each completed 1,762 standard courses (family 2) and 1,728 obstacle
courses (family 5). The [unassisted router](../routing/README.md) completed
1,762 and 1,720. Neither setting searched on family 2. C searched on 10
obstacle courses and D on 19. Episodes ran on GPU for C and CPU for D.
All searches ran on CPU.

## Bot checks

On the [first 64 family-41 courses](../games/single41-first64-courses.json),
each bot matched the simulator run in outcome and tick count. The
table reports finishes. The bots wait 10 ticks at the start and use
`plan_start=1` and `corner_limit=0.25`. With those settings, family 40
validation at seed 0 gave strict scores of 248 for C, 282 for D and 292
for the course-list planner.

| Setting | Offline prismarine-physics | Minecraft Java 1.21.4 |
| --- | ---: | ---: |
| C | [52/64](../games/single41-offline-routeneo/summary.json) | [52/64](../games/single41-live-routeneo/summary.json) |
| D, additional check | [59/64](../games/single41-offline-routeneo-D/summary.json) | [59/64](../games/single41-live-routeneo-D/summary.json) |
| Course-list planner | [55/64](../games/single41-offline-corner/summary.json) | [55/64](../games/single41-live-corner/summary.json) |

The live server made zero corrections. Maximum replay error for C and D
was 7.1 × 10⁻¹⁵ blocks offline and 2.1 × 10⁻¹⁴ live. D requested 427
searches per bot run versus C's 306. Concurrent jobs affected wall times.

## Reproduce

Run these Bash commands from the repository root in the project environment.
The first evaluates C on validation and writes to a fresh directory under
`runs/`. The second runs the offline deployment check.

```bash
export CUDA_VISIBLE_DEVICES=-1
base='"samples":1024,"iterations":25,"horizon":32,"retry_horizon":48,"retries":1,"brake":14,"restarts":3,"seed":0,"plan_on":1'
python -m parkour.route_neo --set single --family 40 --device cpu --parts 16 --jobs 4 \
  --name check-C --assist "{$base}" --out runs/check-C/validation.jsonl \
  --details runs/check-C/details.json.gz

bot="$base"',"plan_start":1,"corner_limit":0.25'
python -m parkour.live --offline --checkpoint results/final_policy.pt \
  --router results/routing/router_policy.pt --assist "{$bot}" \
  --courses-file results/games/single41-first64-courses.json --out runs/check-C-offline
```

For D, append `,"plan_ahead":1` to `base` before running either command.
Use a new name and output paths for each run. To simulate the bots'
start, pass `--settle 10` and the bot settings. Use family 41 only for
testing. Run live without `--offline` after checking offline parity and
accepting the [Minecraft EULA](https://aka.ms/MinecraftEULA).

[Simulator and bot parity tests](../../tests/test_route_neo.py) ·
[Breakdown script](../../scripts/neo_routing_summary.py) ·
[Separate skill validation](skill_validation.jsonl) · [Skill tests](skill_test.jsonl)
