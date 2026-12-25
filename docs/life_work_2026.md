# Version 1: a life in 2026 · Version 2: an employee / business owner

Two embodied modes on top of the tiered `HumanBrain`. Both use the same
biological brain (spiking tiers, neuromodulators, always-on learning,
sleep consolidation) wrapped in an external body: `HumanBrain::external_body`
skips the 2D arena physics, the body layer synthesizes the sensory frame
(from the situation) and reads `decode_motor()`, while the brain's
neuromodulators drive learning and the body state maps to `arena.energy` /
`arena.integrity` so hunger and pain still flow into the brain. Both modes are
deterministic for a given seed.

## Real data, no brainrot

`scripts/fetch_feed.py` builds the information diet from an explicit
allow-list only: `en.wikipedia.org` (REST page summaries) and
`api.open-meteo.com` (weather). It refuses any other host; short-form/social
sources are hard-blocked (`tiktok`, `shorts`, `instagram`, `reels`,
`snapchat`, `twitch`, `threads`, `x.com`, `twitter`, `reddit`, ...) plus a
clickbait/heuristic filter (ALL-CAPS titles, `!!!`, "you won't believe",
"brainrot", "prank", "gossip", "meme", ...), retries politely on HTTP 429 and
respects a user agent and delay. The loader (`src/feed.cpp`) applies the same
`Feed::is_brainrot` filter again on every item, so a hand-edited or poisoned
feed file still cannot inject slop. Work requests are checked with the same
predicate and refused ("Declined: this request is outside the curated
non-brainrot information policy").

Snapshot shipped in `data/feed/` (fetched 2026-12-24):

- `curated.jsonl`: **105 real encyclopedic items** (science, math, computing,
  earth, space, history, geography, civics, economics, health, culture) with
  title, topic, real URL, extract, word count, reading time.
- `weather.json`: real Open-Meteo Berlin snapshot (current 7.8 °C, humidity
  83 %, 7-day daily min/max/precipitation) used by the 2026 calendar.
- Refresh with `python scripts/fetch_feed.py` (topics in `data/feed/topics.txt`;
  `HOME_LAT` / `HOME_LON` / `HOME_CITY` override the location).

Every report carries `info_diet: {curated_only: true, slop_exposure: 0, ...}`.

## Version 1 — a full life from birth to old age (`--life-years N`) and a normal 2026 world

**Full lifespan mode.** `--life-years 85` (1–120 allowed) lives from birth at
`--start-date` (2026-01-01) to death at that age, one day at a time:

- **Stages** by age: infancy (0–2, 14 h sleep), early childhood (2–5),
  childhood (6–12, school 08:30–13:30), adolescence (13–18, school to 15:00),
  young adult (19–25, university/apprenticeship 09:00–15:00), adulthood
  (26–64, career 09:00–17:00), retirement (65+, pension 55% of last salary).
  Sleep need, bedtime, wake-time, activity mix and hunger/fatigue all follow
  age.
- **Education & career**: school performance grows with study days; at 18 the
  brain picks its field from its strongest topic mastery; university
  (Bachelor, possible Master's) or vocational track is chosen by performance;
  first job with a field-specific title, real salary (base by qualification ×
  mastery), yearly raises, promotions every 5 years, retirement at 65. Money
  accumulates salary, pension, meals, social spending, children costs, home
  purchase.
- **Family & life events**: meets a partner (from the brain's social state),
  children (up to 3, named, cost money and time), buys a home, favourite
  subject at 15, health diagnoses (high blood pressure, chronic back pain,
  heart condition) when health thresholds are crossed.
- **Health & aging**: daily health drift combines age (starts 45), stress,
  sleep debt, exercise, sleep sufficiency and fitness; chronic conditions
  accelerate it; a Gompertz-style hazard after 70 (small) plus the fixed
  lifespan boundary; death is recorded with age, date and cause.
- **Brain across a lifetime**: the learning clock is multiplied by age —
  critical-period plasticity ×3 (0–2), ×2.6 (2–7), ×2 (7–13), ×1.6 (13–19),
  ×1.3 (19–26), ×1 (26–65), ×0.75 (65+) — and `--life-focus-every N` (default
  30 days) runs one full neural day (spiking, learning, sleep consolidation,
  neuromodulators, PC actions) every N life days; other days run the body/life
  model using the last sampled brain state, so an 85-year life completes in
  seconds on a small CPU config while the brain scans 86 representative days.
- **Speed control**: `--life-speed D` = simulated life days per wall-clock
  second (0 = unthrottled; e.g. `0.05` ≈ one life-year per 2 minutes,
  `1.0` ≈ 3.3 minutes per year, `30` ≈ a month per second), `--life-focus-every
  N` = neural-day density, `--life-neural-ms` = brain time per focus chunk.
  The report records the target and achieved speed (`achieved_days_per_wall_s`,
  `achieved_years_per_min`).
- **The report** adds a `lifespan` block: person name, birth/death dates, age
  and cause, stage/track/qualification/job/salary/pension/savings, partner,
  children, home, health, `milestones` (110+ events with date and age),
  `years` (one summary per year: job, salary, money, health, mastery, sleep,
  activities, brain learning) and `story`; `write_report` also writes
  `<report>.story.txt` — the readable life story.
- **PC in its life**: with `--pc DIR` the brain writes real files into its
  sandbox: a yearly journal (`journal/<year>.md`), study notes for every
  curated item it reads (`notes/<topic>/<item>.md` with the real source), and
  runs a real `echo` command through the host shell on each neural day; every
  operation is audited in `audit.jsonl`. Example 85-year run on a small CPU
  config (4 s wall, 5.7k life-days/s = 940 years/min): died at 84.99 of old
  age, Master of Natural sciences → Principal investigator → retired,
  partner + 3 children + home, health 1.0 → 0.98 (65) → 0.70 (80) → 0.54 (84)
  with high blood pressure and chronic back pain diagnosed, mastery 9.2/11
  topics, 155k study sessions, 288 PC operations, 86 yearly summaries,
  110 milestones.

`--life DAYS` remains the short multi-day adult mode (previous behaviour).

## Version 1b — PC control (Windows and Linux)

`PcHost` (`include/biobrain/pc.hpp`, `src/pc.cpp`) gives the brain a real PC
on both **Windows** and **Linux**:

- `--pc DIR` enables a sandbox rooted at `DIR` (created if missing; all paths
  are relative to it; absolute paths, drive letters, `..`, `~` and escapes are
  rejected and the resolved path is checked against the sandbox prefix).
- Operations: write/append/read file (creates parent dirs), list directory,
  existence check, run a shell command (cmd.exe on Windows, /bin/sh on Linux,
  cwd = sandbox, 600-char cap, output captured).
- Shell safety policy (`forbidden_command`): blocks destructive and remote
  patterns (`rm -rf`, `del /f/s/q`, `format`, `mkfs`, `diskpart`, `shutdown`,
  `reboot`, `reg delete`, `bcdedit`, `dd if=`, `/dev/sd*`, `sudo`, `passwd`,
  `taskkill`, `kill -9`, `curl`/`wget`, piping to sh/bash, `powershell`,
  `crontab`, `schtasks`, `wmic`, `cd ..`, `../`, `%windir%`, `system32`, ...).
  Blocked attempts are audited and return an error; the engine never
  executes them.
- Audit: every operation (including blocked ones and `init`) appends a JSON
  line `{seq,t,os,op,arg,ok}` to `<sandbox>/audit.jsonl`.
- Desktop input (opt-in `--pc-desktop`, tests do not invoke it): mouse move /
  click / type text via Win32 `SetCursorPos`/`mouse_event`/`keybd_event` on
  Windows and `xdotool` on Linux X11 (reports unsupported when no
  `DISPLAY`/`WAYLAND_DISPLAY`).
- **In life**: journal, study notes, shell echo per neural day (see above).
- **In work (v2)**: with `--pc DIR` the owner/employee writes a real business
  workspace: `business/ledger.csv` (one row per day: date, orders served and
  missed, revenue, costs, profit, wage, reputation, trade mastery),
  `business/answers/<task-id>.md` (question, grounded answer, source,
  confidence, refusal flag) and `business/notes/<topic>/<item>.md` for every
  trade item studied. Work reports include `pc: {enabled, root, os, ops}`.

Standalone unit coverage in `tests/life_tests.cpp` (`test_pc_host`): write /
append / read / list, traversal and absolute-path rejection, forbidden-command
rejection (Unix + Windows + pipe-to-shell), allowed echo execution with
captured output, audit log content, desktop capability query.

## Version 1c — body, life and a normal 2026 world (`--life DAYS`)

`./build/biobrain --life 3 --report life_report.json` (on a CPU dev box add
the small tier flags, see below).

- **World**: real 2026 calendar from `--start-date` (default 2026-01-01),
  weekday/weekend, daylight by season, weather per day (real forecast for the
  snapshot week, deterministic seasonal climate afterwards). Life days run
  07:00 → 07:00.
- **Body and life state**: energy/satiety, hydration, health, fitness,
  hygiene, mood, stress, social connection, sleep pressure and sleep debt,
  money, kcal, step count. Actions: wake, breakfast/meals, commute, work
  09:00–17:00 on weekdays (wage 18 €/h), study curated feed, exercise, social,
  chores, relax, wind-down, night sleep 22:30–07:00.
- **Brain in the loop**: for each activity chunk the body builds the sensory
  frame (light for time of day/activity, speech for work/social, music for
  relax/exercise, food smell for meals, movement for exercise/chores,
  pain/stress), sets hunger/health vitals, and runs `--life-neural-ms` of
  brain time. The brain's `decode_motor()` channels, `learning_drive`,
  `dopamine`, `fatigue` and `curiosity` bias the next activity choice; habits
  are reinforced by satisfaction (mood/energy/stress deltas); neuromodulators
  are released by meals, social contact, work and novel study items; the brain
  sleeps with the body (adenosine tracks sleep pressure) and consolidates the
  day's spike-timing engram overnight.
- **Studying real data**: during study the brain picks a fresh curated item
  (novelty-weighted), gains topic mastery, and repeats reinforce memory;
  aha/novelty releases dopamine and acetylcholine, which raise plasticity.
- **Evolution you can watch**: `--report` JSON has per-day records (sleep,
  study items, energy, mood, stress, fitness, money, sleep debt, mastery sum,
  brain spikes, new learned synapses, consolidation, rewires), topic mastery,
  learned habit weights and totals; the trace (same JSONL) lands next to it.

Example 3-day scaled run (400k census, 32 modules, 400 warm, 64 hot):

```
2026-01-01 sleep 8.1h study 3 energy 0.35 mood 0.80 mastery 0.17
2026-01-02 sleep 8.4h study 4 energy 0.34 mood 1.00 mastery 0.39
2026-01-03 sleep 8.2h study 18 energy 0.42 mood 1.00 mastery 1.38
brain: learned_synapses 553, consolidated 1551, edge_updates 10368
info_diet: curated_only true, slop_exposure 0
```

The study habit (0.46) and curiosity compound over days while the body keeps
a regular sleep schedule; that trajectory is the evolution report.

## Version 2 — employee, or owner of a business (`--work owner|employee`)

This is the continuous-awake brain that works for us for a 8–10 hour shift
(default `--shift-hours 9`, up to 16 allowed). `--work owner` gives it a
business it owns (its own P&L and responsibility); `--work employee` makes it
our employee with a wage and a shift (we are the manager: `--brief` carries
the instruction for the day). `--business` picks the trade from a curated real
knowledge domain:

| business | product | price / cost | capacity | trade knowledge terms |
|---|---|---|---|---|
| `bakery` | loaf | 4.8 / 1.3 | 12/h | nutrition, diet, cooking, hygiene, supply, demand, inflation |
| `bookshop` | book | 16 / 7 | 4/h | library, literature, poetry, history, philosophy, newspaper, education |
| `tutoring` | lesson | 32 / 4 | 2.5/h | calculus, algebra, statistics, probability, education, learning |
| `repair` | repair | 38 / 11 | 2.2/h | battery, solar, photovoltaic, computer, internet, database, cryptography |

**The continuous shift.** The shift is `--shift-hours × 6` work slots of 10
simulated minutes. During the whole shift the brain stays awake (no sleep
triggers; adenosine rises from 0.12 to ~0.67 as `progress` goes 0→1, so
`fatigue` climbs across the 9h); there is no night interruption. After the
shift the brain sleeps 8 h (reported `sleep_consolidation_min: 480`) and the
consolidation kernel replays/stabilizes the learned engram; next day repeats
(`--work-days N`). `awake_continuous_h == shift_hours` is reported per day and
summed.

**What it does each slot** (chosen by the brain, not scripted): `serve`
(attend customers, answer work requests), `produce` (make units from supplies
at capacity × (0.5 + 0.6 × trade mastery)), `stock` (order 30 supplies at 65 %
unit cost), `learn` (study a trade-relevant item from the curated feed →
mastery up), `market` (marketing boost, reputation up), `rest` (micro-rest,
stress down, still awake). Scores combine business need (pending demand,
stock gap, pending tasks, supply level, stress, fatigue) with `--brief`
keywords, brain `decode_motor()` channels, `learning_drive`, `dopamine` and
`fatigue`, plus seeded noise.

**Customers and money.** Demand per slot = base demand/hour × weekend factor ×
weather factor (rain: bakery slower, bookshop busier) × reputation/0.6 ×
(1 + marketing boost) × slot hours; unserved demand becomes `orders_missed`
(reputation suffers). Owner: revenue at price × quality (quality from trade
mastery + reputation), costs = supplies + marketing + daily rent, cash,
profit = revenue − costs, `role_income = profit`. Employee: no capital risk,
wage = hourly rate × shift hours × performance (0.7 + 0.3 mastery + 0.2
reputation − 0.2 stress), `role_income = wage_total`.

**Work requests — answers as the deliverable.** Requests come from `--tasks
FILE` (JSONL `{"id","question","kind"}` or plain lines), `--ask TEXT` (one
request, JSON to stdout), and then automatically generated customer questions
built from real curated items of the trade. Answering is brain-grounded
retrieval, never generative slop: tokenize the question → retrieve top
curated items (TF-IDF style) → take the leading sentences of the best real
extract and append `[Title - URL]`; confidence = retrieval score / (score + 5)
× trade mastery factor × learning-drive factor; if no curated item scores
above threshold it honestly abstains ("Not enough grounded knowledge in the
curated feed"); slop requests are refused. Each answer raises trade mastery
slightly and is written to `--output` JSONL (id, kind, role, question, answer,
source_title, source_url, confidence, refused). `--brief` steers the shift,
e.g. `--brief "answer the customer tasks first, keep learning"`.

Example (employee, bookshop, 8 h shift, 5 real tasks including one brainrot
request and one nonsense question): all 5 assigned tasks completed inside the
shift; photosynthesis / inflation / immune-system answers cite the matching
Wikipedia source with confidence ~0.65-0.70; the "viral TikTok brainrot
script" request is `refused: true`; "zxqvbn qwertyuiop" abstains with
confidence 0; wage ≈ 135 €, shop revenue ≈ 339 €, night consolidation runs.

Example owner (bookshop, 9 h, 2 days): 18 awake hours total (9 continuous per
day), 60 customer requests answered and saved, 37 orders served, 17 stock
produced, profit ≈ 519 €, trade mastery 0.15 → 0.93, 12 trade items studied,
night sleep consolidated the engram on both days.

```
./build/biobrain --work owner --business bakery --shift-hours 9 --work-days 7 --report work_report.json --output orders.jsonl
./build/biobrain --work employee --business bookshop --shift-hours 8 --tasks tasks.jsonl --output results.jsonl --brief "answer the customer tasks first, keep learning"
./build/biobrain --ask "How does the immune system work?" --work owner --business tutoring
```

(`work_report.json` also gets `work_report.json.trace.jsonl` with one line per
day; `results.jsonl` holds every answered customer/question output.)

## Running on a CPU dev box

The full 100B human preset needs ~9.6 GiB and the GPU for real speed; for a
CPU demo use the small tier config (runs a simulated day in well under a
second):

```
BASE="--mode tiered --neurons 400000 --modules 32 --degree 4 --warm 400 --hot 64 --hot-block 16 --vram-gb 4 --learn-ms 20"
./build/biobrain $BASE --life 3 --life-neural-ms 20 --report life_report.json
./build/biobrain $BASE --work owner --business bookshop --shift-hours 9 --work-days 2 --shift-neural-ms 20 --report work_report.json --output orders.jsonl
./build/biobrain $BASE --work employee --business bookshop --shift-hours 8 --tasks tasks.jsonl --output results.jsonl --report work_report.json
```

## Honest limits

- Life and work use **neural bursts**: each activity / work slot runs
  `--life-neural-ms` / `--shift-neural-ms` of neural time (default 100 ms)
  while the life clock advances by the activity's real duration (minutes).
  The brain's spiking, plasticity, neuromodulation and sleep consolidation are
  real and brain-driven per burst, but the neural clock is not run
  continuously across all 24 hours / the full shift unless you raise those
  flags (which costs CPU/GPU time linearly).
- Version 2 answers by grounded retrieval + extractive use of real curated
  text with citations, abstention, refusal and continuous learning; it is not
  a free-form language generator, and the business economy is a compact
  deterministic model, not a market simulation. What makes it "like an AI but
  better" is the parts measured here: every answer is grounded and cited or
  abstained, it never touches brainrot, it works an uninterrupted 8–10 h
  shift, learns the trade, and consolidates during sleep.
- The real corpus is a snapshot of English Wikipedia summaries (105 topics)
  and one weather snapshot; refresh with `scripts/fetch_feed.py`.

## Eyes and whole-brain physiology in the life

Starting with this version, LifeSim also runs the eyes (retina -> LGN -> V1 ->
streams -> IT, fed with real photographs matched to the activity) and the
whole-brain `NeuroSystem` (circadian SCN, sleep architecture, HPA/SAM
endocrine, immune, autonomic, gut-brain, reflexes, cerebellum, hippocampus,
basal ganglia, brainstem nuclei, audition, olfaction, gustation, touch,
vestibular, glia, EEG/BOLD). Reports carry `vision`, `neuro`,
`neuro_census` and `sleep_architecture` blocks; winter/stress/sleep-debt
trigger illness episodes with fever and recovery milestones. See
docs/real_brain.md for the full inventory and `--see IMAGE.ppm` to run the
eyes on any image.

## Verification

`tests/life_tests.cpp` additions for the full life, speed and PC:

- `test_pc_host`: sandbox file operations, confinement, shell allow/deny,
  audit;
- `test_life_lifespan`: 14-year life from birth to death (`--life-years 14`,
  focus every 365 days, `--pc` sandbox): born/first-word/school milestones,
  PC journal, study notes and audit written; then a 70-year life (no bursts)
  verifying first job, partner, children, retirement, qualification, mastery,
  `lifespan` report sections and `achieved_years_per_min`; plus a 1-year
  paced run with `--life-speed 40000` verifying the speed control does not
  block and is reported;
- `test_work_owner` now also enables `--pc` and checks the ledger, answers
  directory and `pc.enabled` in the report.


`tests/life_tests.cpp` (run by `ctest`):

- feed fixture with a slop item: filter drops it, counts rejection; real feed
  loads (≥20 items, weather Berlin), retrieval finds Inflation for an
  inflation query and Photosynthesis for a photosynthesis query; brainrot
  predicate on tiktok/shorts/ALL-CAPS/brainrot text;
- 2026 calendar/rollover/weekday/daylight; life 2-day run: external body (no
  arena physics), full 24 h days, 5–11 h sleep, study of curated items, zero
  slop exposure, mastery growth, brain plasticity + sleep consolidation
  active, report fields, determinism;
- owner work day: 9 h shift = 540 continuous awake minutes, 480 min sleep
  consolidation, customers arrive and served + missed = arrived, production,
  profit = revenue − costs ≥ rent, trade mastery and outputs with citations,
  owner report fields, determinism;
- employee with tasks file: all assigned + customer tasks done, grounded
  answers cite Photosynthesis / Inflation / Immune system with confidence,
  brainrot request refused and counted, nonsense question abstains at 0
  confidence, wage earned, 8 h continuous awake, output JSONL written and read
  back;
- `--ask` single request (grounded and refused paths).

## Computer use, skills and the studio (added)

See `docs/computer_use.md` for the full design.

- `SkillEngine` (`src/agent.cpp`): `code` (Python programs that self-test and
  are executed), `science` (projectile, pendulum, Ohm, decay/carbon, ideal
  gas, logistic, free fall, Snell with numeric residuals), `web` (responsive
  HTML/CSS with tokens, WCAG contrast checks, preview render), `design`
  (palette, contrast, type scale, SVG logo), `data`, `writing`, `qa`, plus
  the `SkillBook` XP/level/proficiency model. Brainrot is refused before
  routing.
- `VirtualDesktop` + `ComputerAgent`: simulated 960×600 desktop rendered to
  64×64 and perceived by `VisualSystem`, with window focus, keyboard typing,
  Ctrl+S/Ctrl+C/Enter, terminal command execution and visual-change
  detection; every step is logged.
- Work v2 `--business studio`: Bright Pixel Studio; customer orders become
  skill requests (code/science/web/design/data/writing/qa) done through the
  computer-use agent; the PC sandbox receives artifacts, answers, studio
  brief, ledger and notes. Tasks with `"kind":"code"` etc. work in any
  business; `--ask` uses the router.
- Life v1: studying practices skills by topic; from age 13 a skill task runs
  on every 40th computer focus day (max 40) through the agent.
- Real desktop: `--computer-use --pc DIR --pc-desktop
  --computer-actions "capture;move:X,Y;click;dclick;scroll:N;key:CTRL+L;type:TEXT;wait:MS"`
  captures the real screen into the eyes after each step.
- Reports add `skills`, `artifacts`, `agent` (work) / `computer_agent` (life);
  outputs add `skill` and `files`. Tests: `tests/agent_tests.cpp`
  (12 groups incl. live screen capture when a desktop is available).

## Mind: affect, self-model, understanding, life engine (added)

See `docs/mind.md`. The life report now carries `affect` (12 appraised
emotions, valence, arousal, dominance, tonic/phasic mood, feeling words),
`affect_stats` (updates, mean/peak/trough valence), `self_model`
(20-d self vector, online forward model predicting its own next state,
efference-copy agency attribution, emotion interpreter, metacognitive Brier
score, traits, self-description, reflections, what-makes-me-feel,
autobiographical chapters), `understanding` (200-term distributional concept
space, is-a/part-of/causes/used-for relation graph extracted from the
curated feed, TinyNet domain classifier accuracy vs majority baseline) and
`life_engine` (actor-critic TinyNet policy over study/exercise/social/
chores/relax/computer driven by `--values`, with learned_priorities,
chosen_share and per-act reward). Each day record adds `valence`, `arousal`,
`feeling`, `dominant_emotion`, `self_prediction_error`; the story file ends
with the self-description, reflections and final feeling.
CLI: `--values "curiosity=0.9,health=0.6,..."` and `--mind "QUESTION"`
(ask the understanding system directly; prints answer, explanation,
confidence, evidence, related concepts and the understanding summary).
Tests: `tests/mind_tests.cpp`.

## Voice, persistent memory, flesh (added)

See `docs/soul.md`. Life accepts `--memory DIR` (shared persistent memory
that chat and later runs load), simulates a `flesh` tissue model (growth,
aging, temperature, wound healing; pain feeds affect), records memories for
milestones/years/days and consolidates them during sleep, saves self/feeling/
values/skills profile at the end, and reports `flesh`, `memory`, `speech`.
Per-day records add `core_temp`, `comfort`, `wound`. Chat and voice:
`--say`, `--chat`, `--voice FILE`, `--speak`; default atlas is now `cortex`
(70B cortical neurons, 516.3T synapses); `--gpu rtx6000pro` selects the
96 GB profile. Tests: `tests/soul_tests.cpp`.
