# Project results

The [report](docs/report_draft.md) covers the experiments through 2 November 2026.
The [result tables](results/README.md) and [data index](results/DATA.md) link
each measurement to its run. Open [the showcase](results/showcase.html)
locally for the videos and interactive replays.

## Findings

- **Generalization.** With the course list, the final policy completed 98.4%
  of 1,200 standard and 95.2% of 1,200 obstacle courses in simulation.
  On the hardest level those rates fell to 93.5% and 81.0%.
- **Transfer.** The offline bot and Minecraft Java 1.21.4 bot each completed
  59/60 standard, 57/60 obstacle and 3/4 hand-designed courses. All 124 outcomes
  matched simulation, with zero server corrections for this policy.
- **Routing.** With just the goal and nearby blocks, a [learned router](results/routing/README.md)
  improved simulator completion over greedy routing by 5.5 percentage points
  on standard courses and 4.5 on obstacle courses. The jumping policy stayed fixed.
- **Specialization.** [Distillation](docs/combine_policies.md) reached 86.45%
  mean test success across four simulator skill groups. Joint PPO alone reached
  83.70%. A gate choosing experts at the start and on each new landing reached 86.80%.

## Harder courses

A neo is a jump around a wall. The original demonstration-trained neo policy
completed 29.0% of 210 held-out level 6–8 courses containing at least one neo in
simulation and 11/31 on a server.
The controlled tests below instead assign a specialist to each difficult
section and use the final policy for ordinary jumps. The planner searches for
actions during play. The specialist runs without search.

| Course type | Simulator test, specialist | Simulator test, planner | Minecraft, specialist |
| --- | ---: | ---: | ---: |
| One neo, version 3, four test sets | 86.25% of 1,280 | 88.4% of 1,280 | 55/64 |
| Two neos | 236/320 | 245/320 | 48/64 |
| Slime pads | 261/320 | 305/320 | 48/64 |
| Narrow posts | 285/320 | 311/320 | Not tested |
| Water | 260/288 | 284/288 | 60/64 |

Simulator scores for neos require visiting each takeoff and target in order.
Minecraft scores count finishes. The one-neo comparison pools original and additional tests. Individual sets
vary by about four points. The current `neo_skill.pt` also trains on two
neos. With the learned router switching skills, it completed 240/320 two-neo
courses in simulation and 50/64 in Minecraft. See [routing around walls](results/neo_routing/README.md)
for separate results with search.

## Limitations

The bot reads block geometry and motion directly. Wall corners can trigger
server corrections in other runs. The standard observation cannot distinguish
slime from stone, and the builder accepts only supported blocks. Performance
on arbitrary maps remains unmeasured.
