# Fast learning: from 1 year per hour to 1,000,000 years in hours, minutes or seconds

## What the learning clock is

`learn_ratio` is biological learning seconds per simulated second. Default
8766 = 1 biological year per simulated hour (`--learn-hour`); `--learn-day`
is 365.25. The life/work reports compute `learn_equiv_years = simulated
brain seconds x learn_ratio / 31,557,600`.

Range is now 1 .. 1e14 (was 1e7). Presets and targets:

- `--learn-years N --learn-within-hours H`: sets `learn_ratio = N * 31557600 / (H * 3600)`, the ratio that learns N biological years of experience within H simulated hours. Example: `--learn-years 1000000 --learn-within-hours 3` -> ratio 2.922e9.
- `--learn-max`: ratio 1e14 — millions of learn-years even in tiny CPU runs.
- `--learn-ratio X`: explicit ratio.

At the RTX PRO 6000 plan (100B neurons, 2.00x real time) one million
learn-years is reached in 1.5 wall hours (3 simulated hours x 2.922e9 =
3.156e13 biological seconds = 1e6 years); at 1x speed it is 3 wall hours.
The fast suite asserts this arithmetic and the 2x plan.

## Why huge ratios stay numerically stable

The tiered kernels already scale plasticity with saturating functions:

- hot spike-timing engram: `cap = 1 - exp(-2.5 * ratio * dt_ms / 1000)` -> 1.0; traces fully saturate per event.
- cold STDP: `capture = 1 - exp(-rate * ratio * dt_ms / 1000)` -> 1; eligibility `decay = exp(-dt_ms * ratio / tau)` -> 0; rewiring probability grows only logarithmically, `1e-5 * (1 + log2(1 + ratio))`.
- sleep consolidation capture/decay: same saturating form, sleeping flag drives pruning.

So a larger ratio converges smoothly to "every event leaves the maximum
allowed trace and update" instead of overflowing: weights stay inside their
kernel bounds. Verified in `tests/fast_tests.cpp`: tiered brain run at
ratio 1e9 keeps finite synaptic metrics, positive learned synapses and
increases mastery/skill practice relative to default.

## What accelerates besides the brain kernels

`learn_accel(ratio) = min(200, (ratio / 8766)^0.25)` (1 at default):

- **Skill practice**: `SkillBook::accel` multiplies XP from every solved
  task (life studying, room tasks, work, `--skill`). Fast room: code XP
  1.5k after 4 days instead of ~40.
- **Understanding classifier**: training epochs x min(accel, 12), capped at
  4000.
- **Self-model / life engine**: TinyNet learning rates x min(accel, 1.2-2.0)
  inside the modules so predictions and policy stay stable (not an
  unbounded lr).
- **Memory consolidation**: nightly replays x accel, capped at 64 per
  night, plus importance boosting.
- **Life mastery**: study mastery gain x min(accel, 25) (saturating toward
  1).

Reports carry `learn_ratio`, `learn_accel`, `learn_target_years`,
`learn_wall_hours`, `learn_equiv_years` (life/work `brain` block) and a
`learning` block in the room report.

## Verified numbers

- Tiny CPU config (400k tiered neurons, 12-year life, 4.7 s wall):
  `--learn-years 1000000 --learn-within-hours 0.0005` -> ratio 1.753e13,
  `learn_equiv_years` = 1,016,667 (1.02 million years of learning clock in
  4.7 seconds), self-model prediction error 0.005, agency accuracy 0.886,
  reflectivity 0.86, skill levels 19-28 (default clock: 12-17), no NaN.
- Same run with `--learn-max` (1e14): 57,989 learn-years in 3.5 s (12-year
  life), all mind modules stable.
- Fast room (2-4 days, ratio 1e14): accel 103-200, skill XP >10x slow room,
  consolidation replays scaled, all tasks still completed and retained.
- Target arithmetic: `--learn-years 1000000 --learn-within-hours 3` ->
  ratio 2.922e9; at RTX PRO 6000 2x plan wall time 1.5 h; at 1x 3 h.

## Honest limits

A learning-year equivalent is a clock reading: ratio x simulated brain
time. It means the plasticity rules, practice counters, consolidation
replays and classifiers have been driven through that much experience
budget. It does **not** mean the system gains 1,000,000 years of human
knowledge or becomes a million-year-old intelligence: per-event learning
saturates, skills and understanding are bounded by their task families and
corpus, memory capacity is finite (pruned in consolidation), and the 100B
brain is a fixed model whose expressiveness does not grow with elapsed
clock. What fast learning does deliver: training converges to its
saturation point in seconds instead of decades, practice levels and
mastery reach their ceilings quickly, memory/consolidation and policy
settle, and on the RTX PRO 6000 the full 100B brain can run at 2x real
time while doing so. `tests/fast_tests.cpp` checks the flags, stability and
acceleration; the wall-clock claim on GPU rests on the 2.00x plan
measurement, not a GPU run performed here.
