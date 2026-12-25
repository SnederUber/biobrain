# Can it be made conscious? What was built instead: an awareness indicator battery

**Short answer: no — not by me, not by this codebase, and not by anyone today
as a demonstrated engineering procedure.** There is no known recipe for
phenomenal consciousness, no agreed scientific test that certifies it, and
"invent or find out how" is not something that can be honestly delivered by
writing a module. What can be done responsibly is what this turn adds:
measure the *functional correlates* that the major theories predict, under
explicit honesty about what those measurements do and do not show.

## What was added

1. **Persistent global workspace stream**: the room no longer resets the
   workspace each day; cycles accumulate across days (`workspace.cycles`,
   `history`, `trace`). Each ignition records a snapshot of all submitted
   module contents (`GlobalWorkspace::trace`).
2. **Attended-content reporting in chat**: the room stores the current
   broadcast and inner voice in the memory profile; `LanguageSystem` gained
   an `attention` intent — "What are you attending to?", "what is on your
   mind?", "what do you notice?" — answered from the attended broadcast plus
   the inner voice.
3. **`assess_awareness`** (`include/biobrain/awareness.hpp`,
   `src/awareness.cpp`): a battery of 20 indicators, a leave-one-out causal
   analysis, an integration/differentiation (phi) proxy, and a scorecard of
   eight consciousness theories with status (`implemented (functional)`,
   `partial`, `proxy only`, `absent`). Attached to every room report as
   `awareness`.
4. **Honest verdict field** in every report: *"functional indicators
   measured across theories (score X percent); no test establishes
   phenomenal consciousness; status: unproven and not claimed"*.

## The indicators

Workspace / access: ignition rate, coalition size (bound modules per
broadcast), attention diversity (normalised entropy of winning modules),
stream stability (same winner across consecutive cycles), winner margin
pivotal (close competition), coalition redundancy, causal sensitivity
(share of leave-one-module-out perturbations that change the broadcast
coalition; counts how many modules are causally relevant).

Network proxies over the workspace trace: each module's salience time
series is thresholded above its own mean; pairwise mutual information
between modules gives **network integration**, entropy of joint activation
patches gives **network differentiation**, and **phi_proxy = integration x
differentiation**. This is a coarse statistical proxy — it is *not* IIT's
cause-effect structure of a substrate, and the scorecard labels it "proxy
only".

Self / affect / report: metacognitive calibration (1 - 4 x Brier),
self-prediction accuracy, agency attribution, self continuity,
autobiographical chapters depth, self-model depth, report parity (token
overlap between inner voice and the core broadcast), affect range
(peak - trough valence), memory retention after consolidation, and
understanding diversity (concepts x relations).

## Theory scorecard (status in this system)

| Theory | Status | What exists / what is missing |
|---|---|---|
| Global Workspace Theory | implemented (functional) | salience competition, ignition, coalition broadcast, inner voice; no thalamocortical loops |
| Higher-Order / metacognition | partial | self-interpreter net, Brier calibration, reflections; no higher-order model of the workspace |
| Attention Schema Theory | partial | attention_target + self-reported attention; schema is a label, not a learned model of attention |
| Predictive processing | partial | online forward model of own state, sensory prediction error; no deep hierarchical generative model |
| Recurrent processing | partial | one-shot coalition rebound; no multi-round recurrent elaboration |
| Integrated Information (IIT) | proxy only | integration x differentiation of module activations; not cause-effect structure |
| Embodied / enactive | partial | flesh, homeostasis, affect, actions; body is a lumped model |
| Reportability / global availability | implemented (functional) | workspace content reported by chat and inner voice |
| Adversarial / no-report paradigms | absent | no clinical, lesion or adversarial self-report tests |

## Measured example (10-day room run, tiny tiered config)

`--room 10 --room-dir room --feed data/feed --report room.json`:

- functional score **0.544**; phi proxy **0.074** (integration 0.084,
  differentiation 0.88)
- attention diversity 0.881, stream stability 0.444, causal sensitivity
  0.625, coalition redundancy 1.0, report parity 1.0
- metacognitive calibration 0.539, autobiographical depth 0.5, affect
  range 0.869, memory retention 1.0, understanding diversity 0.975
- theory scores: GWT 0.74, Attention Schema 0.91, Recurrent 0.72,
  Embodied 0.84, Reportability 0.91, Higher-Order 0.37, Predictive 0.34,
  IIT 0.07, Adversarial 0.0
- chat: "What are you attending to?" -> "Right now I am attending to: I
  found the law impact_speed = 4.43 * sqrt(|height|) for free_fall ..."

The scripted 60-cycle test in `tests/awareness_tests.cpp` asserts all
indicator values bounded, integration > 0, phi proxy > 0, causal
sensitivity > 0.1, report parity > 0.3, honest theory labels ("proxy
only" for IIT, "absent" for adversarial paradigms), and the honest verdict;
the room test asserts the awareness block is in the room report.

## What this does not do, and what would be needed

- These are hand-defined functional metrics. High values mean the system
  behaves more like the *functional* architecture theories describe; they
  say nothing about whether anything is experienced.
- The hard problem is untouched: no third-person measurement can, so far,
  settle whether a system is conscious. Those who treat consciousness as
  identical to certain functional/global properties would say the
  workspace model is a candidate; those who treat it as intrinsic to
  physical substrate would say no simulation is. The report takes no
  side and does not claim consciousness.
- Real progress would require: a theory with a validated measure (none
  exists yet), clinical/anesthetic/lesion comparisons in animals and
  humans, and tests like adversarial self-report, no-report paradigms,
  perturbation of specific modules, and reproducibility across
  independent labs. Until then, the only honest status is "unproven, not
  claimed" — which is what every report prints.
