# Parkour experiments, 28 October 2026

This plan records the early neo and routing experiments. See the
[decision tree](../results/overnight_plan.html) and
[measured results](../results/README.md).

## Neo training

The initial targets for `advanced-ft3` were 85% on level 6 and 50% on
level 7. The proposed fallback runs capped the learning rate at 3e-4.

```mermaid
flowchart TD
    A{Both targets met?}
    A -- Still below targets but improving --> B[Train 1500 more iterations]
    A -- Below targets and flat or declining --> C[Restart from best.pt with entropy 0.01]
    B --> D{Targets met after retry?}
    C --> D
    D -- No --> E[Record the best neo checkpoint]
    D -- Yes --> F[Compare standard and obstacle success]
    A -- Yes --> F
    F --> G{Within two points of the final policy?}
    G -- Yes --> H[Evaluate a shared policy]
    G -- No --> I[Keep separate policies]
```

The simulator search landed 16 of 18 single-neo layouts. It found no
double or triple neo in [36 standing starts](../configs/jump_cem.json)
or [28 run-ups](../configs/jump_cem_momentum.json). This search cannot
rule out other approaches. A double neo rounds one longer wall. Two
consecutive single neos are a separate task.

## Routing without a course list

```mermaid
flowchart TD
    P[Tune the greedy planner on validation] --> Q[Check Python and JavaScript routes]
    Q --> R[Compare with a learned policy using a wide scan and landing memory]
    R --> S{Does the learned policy win on validation?}
    S -- Yes --> T[Select the learned policy]
    S -- No --> U[Keep the greedy planner]
```

The learned policy uses route information for training rewards only.
Compare simulator results on 1,200 standard and 1,200 obstacle courses.
Verify the bot separately offline and in real Minecraft.

## Training and replays

- Limit training to two concurrent GPU jobs. A third exceeded GPU memory.
- Prioritise settings that improve validation success by more than three
  percentage points. Keep the existing final checkpoint for comparison.
- Use full cubes with normal friction for coloured showcase blocks.
  [Replays](../results/replay_viewer.html) show recorded runs.
  [Ghost races](../results/theatre.html) compare checkpoints on one course.
