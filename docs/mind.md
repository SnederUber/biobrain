# Self-model, feelings, understanding, and the life engine

`include/biobrain/tinynet.hpp`, `src/tinynet.cpp`,
`include/biobrain/mind.hpp`, `src/mind.cpp`. Wired into `LifeSim` and
reported in the life report as `affect`, `affect_stats`, `self_model`,
`understanding`, `life_engine`; each day carries `valence`, `arousal`,
`feeling`, `dominant_emotion`, `self_prediction_error`.

**Honest scope, up front.** These are functional models of the *functions*
people describe when they say self-awareness, feelings and understanding —
not phenomenal experience. Nothing here claims a subject that feels
anything. The self-model gives the system a representation of itself and the
ability to predict, attribute and narrate its own states; the affect system
gives it appraisal-driven affective states that steer decisions; the
understanding system gives it grounded concepts and relations it can reason
over; the life engine is a small reinforcement-learning policy. None of that
is a proof or a mechanism of consciousness.

## TinyNet (the custom little neural network)

`TinyNet` is a small multi-layer perceptron written from scratch in C++
(no libraries): layer dims, tanh hidden layers, output kinds Linear, Softmax
or Tanh, Adam optimiser with bias correction, `train_mse`, `train_value`,
`train_policy` (REINFORCE / cross-entropy gradient with optional entropy
bonus), `eval`, `policy_entropy`, text `save`/`load`, seeded deterministic
initialisation. Used by all three learning parts below.

## AffectSystem — feelings

`Appraisal` is the input: goal congruence, novelty, threat, certainty,
agency, norm compatibility, social warmth, loss, energy, stress, drive,
fatigue, during-sleep. `AffectSystem::appraise` constructs 12 emotions from
those appraisals (constructivist appraisal theory, reduced-order):

joy, sadness, fear, anger, surprise, curiosity, contentment, love, shame,
pride, gratitude, fatigue.

Emotions are smoothed (EMA), bounded [0,1], and combined into core affect:
`valence` [-1,1], `arousal` [0,1], `dominance` [0,1], `mood_tonic` (slow
mood), `mood_phasic` (valence minus tonic). `feeling_words()` gives the
short reportable phrase ("contentment, a little sadness", "curious,
slightly tired"). During sleep, fear/anger/joy are damped and contentment
rises (`rest`/`during_sleep`).

In the life sim, every activity chunk produces an appraisal from what
changed (mood, energy, stress, health), novelty (study/computer, brain
novelty), threat (stress, immune cytokines, low energy), warm social contact
(socialising, partner/family at relax or eat), sleep, and the affect then
enters the self-model and the policy input. `PcHost`-independent; nothing
outside the mind state is needed.

## SelfModel — a model of oneself

A 20-dimensional current self vector: energy, health, fitness, hygiene,
social, stress, mood, valence, arousal, drive, fatigue, and the emotions
joy, curiosity, fear, sadness, contentment, love, anger, pride, gratitude.
Every chunk (`observe`):

1. **Self-prediction / forward model** (`TinyNet` 26→24→20): predicts the
   next self vector from the previous self vector + one-hot of the
   discretionary act; trained online on its error. `self_prediction_error`
   is the smoothed error.
2. **Agency (efference copy)**: compares the prediction error using the act
   actually taken with the prediction error using an alternative act; if the
   taken act predicts better, the change is attributed to the self.
   `agency_accuracy` is the running rate (chance = 0.5).
3. **Self-interpreter** (`TinyNet` 20→16→12): reads the self vector and
   learns to predict the current emotion profile — a metacognitive readout.
4. **Metacognitive calibration**: predicted self-knowability (from the
   prediction error) vs whether the prediction actually landed; Brier score
   and `metacog_brier`.
5. **Traits**: slow EMAs of behaviour and state — curiosity, sociability,
   activity, steadiness, openness, conscientiousness — compiled into
   `self_description()` ("I am a curious, selectively social ... person.
   Latest chapter: ...").
6. **Autobiographical narrative**: milestones (born, first word, school,
   graduation, job, partner, children, retirement, death) written as dated
   chapters by `note_event`; the last six are reported.
7. **Self-knowledge of contingencies**: mean valence experienced per
   activity → `what_makes_me_feel()` ("socialising (0.39), studying
   (0.34), ...").
8. **Reflections** (`reflect_lines`): compares average valence in the
   earlier vs later half of life, states how well it predicts itself and
   attributes change to its actions, and what feels good.
9. `reflectivity_index`: composite of self-prediction skill, metacognitive
   calibration, narrative depth, self-continuity — a descriptive metric of
   how developed the functional self-model is, not a measure of awareness.

## Understanding — concepts, relations, questions

`Understanding::build(feed, seed)` learns from the curated corpus only:

- **Concept space**: top 200 content terms; item co-occurrence → positive
  PPMI → seeded random projection to 24 dims → L2-normalised vectors.
  Neighbours are meaningful: photosynthesis → plants, organisms, processes;
  neuron → cell, types, activity.
- **Relation graph** from sentence patterns: `is a / is an` (is-a), `is a
  type/kind of` (is-a), `is part of / is made of` (part-of), `causes /
  leads to / results in / produces / triggers` (causes), `is used for/to/by`
  (used-for). About 74 relations from 105 articles (66 is-a), stored with
  source title and weight.
- **TinyNet comprehension classifier** (24→24→8 softmax): concept vector of
  an item → broad domain (science, life, computing, society, culture, earth,
  math, everyday); 80/20 hold-out split; reports `classifier_accuracy`
  alongside `majority_baseline` (about 0.67 vs 0.54).
- **`teach(type, a, b)`**: one-shot relations. After teaching robin is-a
  bird, bird is-a animal, animal is-a organism, "Is a robin an animal?" is
  answered Yes with the chain robin -> bird -> animal; "Is a robin a fish?"
  is answered No.
- **`ask(question)`** understands: definitions ("What is X?" — is-a header +
  grounded first sentence with citation), is-a questions with transitive
  closure, causal questions ("what causes X?", "why does X happen?", "does X
  cause Y?" — causal edges, then causal-marker sentences, then grounded
  extract with an explicit "no explicit causal sentence found" note),
  relation questions ("How are X and Y related?" — cosine similarity,
  shared neighbours, is-a; unrelated pairs are called "not closely
  related"), similarity ("what is similar to X"), analogy ("X is to Y as Z
  is to ?" and direct `analogy()` vector offset), factual fallback via
  TF-IDF retrieval with citation, honest abstention ("I do not understand
  this yet.") and brainrot refusal.

CLI: `./build_cpu/biobrain --mind "Is a robin an animal?" --feed data/feed`.

## LifeEngine — the little engine that decides how life should be

`LifeEngine` is an actor-critic on two TinyNets:

- State (24): energy, hydration, health, fitness, hygiene, social, stress,
  sleep pressure, sleep debt, mood, valence, arousal, drive, fatigue,
  age/85, hour/24, weekend, retired, plus the six value weights.
- Policy net (24→24→6 softmax) over the discretionary activities: study,
  exercise, social, chores, relax, computer.
- Critic net (24→16→1) estimating value.
- Reward = 2.2 × (utility(next) − utility(prev)) + small activity bonuses
  weighted by values − penalties for exhaustion, stress overload and sleep
  debt, where utility is a weighted sum of health, social, calm, security,
  curiosity and achievement terms. `LifeValues` (curiosity, health, social,
  security, calm, achievement; default 0.5–0.7) is configurable with
  `--values "curiosity=0.9,health=0.6,social=0.4,calm=0.4,achievement=0.7"`.
- In `LifeSim::choose_act`: the six policy logits enter the decision as a
  bounded bonus `0.9 * tanh(logit - mean)`, so the learned policy steers
  the person while instincts, habits, noise and the diary of the day still
  act. After each chosen activity `observe()` does a policy-gradient step
  with the bootstrapped advantage and a value-regression step (every other
  choice, with an entropy bonus), and records per-activity counts, mean
  reward and running action probabilities.
- Report (`life_engine`): choices, reward/value/entropy/advantage EMAs,
  values, `learned_priorities` (running average of the policy's action
  distribution), `chosen_share` (what was actually chosen), `act_stats`.
  With high curiosity the engine concentrates on studying (~0.9 of choices);
  with curiosity low and calm/health high it shifts a large share to
  socialising/relaxing while studying drops — the value profile steers how
  the life is lived.

## What this is not

- Not self-awareness: a forward model of one's states, agency attribution,
  narrative chapters and reflections are the functional ingredients people
  point to; having them is not evidence of subjective experience, and the
  JSON says so in `honest_note`.
- Not feelings as qualia: affect is appraisal-driven variables with
  behavioural and decision effects.
- Not human understanding: 200 concepts, ~74 extracted relations, a
  distributional similarity space and an MLP classifier; it answers the
  question forms above and abstains outside them. It cannot follow
  arbitrary argument, does not read new text it was not built on, and its
  analogies are vector offsets that are often wrong.
- Not a human deciding a life: a 1.2k-parameter policy over six leisure
  activities under six value weights, with a gated influence on a richer
  hand-built day model.

Tests: `tests/mind_tests.cpp` — TinyNet (XOR, clustering, determinism,
save/load), affect (positive/threat/warm/sleep/neutral appraisals, bounds,
decay), self-model (prediction error falls, agency above chance, Brier,
traits, narrative, reflections, honest JSON), understanding (concepts,
neighbours, is-a closure and one-shot teaching, causes, definitions,
relations, similarity, analogy, abstention, refusal, classifier vs
baseline), life engine (softmax, reward shaping, policy-gradient learning,
value steering, save/load), 10-day deterministic life with mind report
sections, and a 7-year lifetime with autobiographical chapters.
