# Creating: finding laws, inventing programs, proposing inventions, the room, and the global workspace

Honest scope first: **this does not make the system conscious.** The
global workspace is a functional model of the *architecture* associated
with conscious access (global broadcast, ignition, attention schema,
metacognitive self-report) and the reports say so in their `note` field.
Invention, discovery and synthesis below are real working algorithms inside
their domains; none of them is general human-like creativity.

## Finding things out — `EquationFinder` and the lab (`src/create.cpp`)

- `parse_csv` reads a header row and numeric columns.
- `EquationFinder::discover(data, target, seed)` searches for a law that
  maps input columns to a target column: it builds a basis of candidate
  terms per feature (constant, x, x^2, sin, cos, sqrt|x|, log|x|, exp(x),
  1/(|x|+0.001)) plus pairwise products x_i*x_j, fits linear-in-parameters
  models with an intercept by ridge least squares, searches subsets with a
  beam search (top 8 subsets per size, up to 4 terms), selects the model by
  validation R^2 with a parsimony penalty, rounds coefficients to simple
  rationals (1/2, 1/3, 0.5, decimals), and reports train/test R^2 and maximum
  relative error on a held-out split. `DiscoveredLaw::eval` evaluates the
  found law on new inputs; `json()` reports it.
- `lab_discover(phenomenon, n_experiments, seed, log)` is the active
  experiment loop on six built-in devices with noisy measurements:
  pendulum (`period = 2*pi*sqrt(L/g)`), spring (`2*pi*sqrt(m/k)`), resistor
  (`V = 47*I`), projectile range (`v^2*sin(2*45deg)/g`), free fall
  (`v = sqrt(2gh)`), square area (`s^2`). It chooses space-filling
  experiment points, runs the device, fits a law with the finder, adds more
  experiments if needed, then verifies by predicting new experiments; `ok`
  requires max relative error below 3% on unseen experiments.
- CLI: `--discover pendulum` (any phenomenon) or `--discover data.csv`.

Verified: all six phenomena are recovered from data with test R^2 > 0.99
and <1% error (e.g. `period = 1.986 * sqrt(|length|)`), and a CSV of
`y = 3*x1 + 2*x2` is rediscovered exactly as `x3 = 3 * x1 + 2 * x2`.

## Writing code by search — `ProgramSynthesizer`

Given visible input/output examples of a list-to-integer function, the
synthesizer searches pipelines of list operations (double, inc, dec, neg,
abs, square, even/odd/positive filters, sort, reverse, unique, diffs, tail)
followed by a reducer (sum, max, min, count, product) breadth-first up to
the given depth, checks every visible example, then emits a Python function
and validates it on hidden examples not shown to the search.

Twelve built-in tasks (sum of doubled values, sum of squares, max absolute,
sum of evens, count odds, count positives, sum incremented, sum unique, sum
diffs, product incremented, max negated, min absolute) are all solved and
pass hidden examples; unsolvable tasks honestly report failure.

## Inventing — `Inventor`

For a brief (e.g. "solar energy storage") the inventor takes the nearest
grounded concepts, filters out non-content words and restricts candidates
to words that appear in article titles/topics, then recombines three
concepts with one of four structured templates (cover-the-weakness hybrid,
module inside a system, by-product exchange loop, coupled pair
experiment), attaches the grounded sentences the mechanism comes from,
writes a falsifiable prediction, and scores novelty (1 minus maximum
cosine similarity of the idea's concept vector to the curated articles) and
plausibility (grounding length + known relations between parts). Output is
ranked and deterministic per seed. Limits: it generates testable hypotheses
by structured recombination; it does not build or evaluate prototypes and
cannot tell whether an invention is actually good or new in the world.
- CLI: `--invent "solar energy storage"`.

## The room — multi-day training loop (`src/room.cpp`)

`--room N --room-dir DIR` runs N days in a sandboxed room (the PC sandbox
rooted at `DIR/workspace`, persistent memory in `DIR/memory.txt`, day log
in `DIR/days.jsonl`, report in `DIR/report.json`). Each day:

1. Morning self-check (self-model observation) and, from day 1, a
   **retention test** on facts taught on earlier days.
2. A **grounded question** answered through chat (definition, relation,
   explanation, similarity).
3. **Skill work** rotating code, science, web, design, data, writing, qa
   through `SkillEngine`, saved into the workspace.
4. **Discovery** in the lab: a different phenomenon each day, with report
   written to `workspace/room/discoveries/`.
5. **Program synthesis**: a task from the built-in suite, with a Python
   file (plus asserts) written to `workspace/room/code/`.
6. **Invention** for a rotating brief; ideas appended to
   `workspace/room/inventions/log.md`.
7. **Teaching** new facts through chat, plus a memory note of the day.
8. Appraisal/affect update, self-model observation, workspace ignition
   with an inner voice, an autobiographical chapter, night consolidation
   of memory and a checkpoint of profile, skills and day log.

Verified 6-day room run: 35/35 tasks passed, 6 laws discovered (mean test
R^2 0.998), 6 programs synthesized, 6 inventions, 100% retention of facts
taught days earlier, reflectivity index rising from 0; resuming a second
session continues the day numbering and accumulates memories. Across days
what visibly improves is the self-model and memory (more observations,
chapters, recall hits, lexicon); task competence is already high because
the skill and discovery engines are deterministic solvers — the room is a
scaffold for long unattended runs and checkpointing, not a magic
intelligence gain.

## The global workspace — functional access model (`src/workspace.cpp`)

`GlobalWorkspace` collects competing contents from specialist modules
(affect, self, memory, discovery, invention, attention, prediction error),
ignites the most salient above threshold, forms a coalition of contents
within 0.45 salience of the winner, broadcasts a unified content, writes a
first-person inner voice with a metacognitive self-reflection, and keeps an
attention record and bounded history. It is reported in the room as
`workspace` and in `status_json` with an explicit note that it is a
functional global-workspace/access model (GWT-like ignition + attention
schema + metacognitive monitor), not phenomenal consciousness.
