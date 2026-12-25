# A whole-brain model: everything a brain has, and eyes that see real photographs

This is the honest map of the biological inventory now in the simulator, what
is implemented functionally, what is only a census entry or a coarse module,
and how the eyes work. It is a whole-brain *model* on CPU/GPU — not living
tissue — and it is deliberately broad: every major part of a human brain and
body-brain axis is represented, several are simulated in real detail (eyes,
V1 receptive fields, cerebellum, hippocampus, basal ganglia, reflexes,
circadian/sleep, endocrine, immune, autonomic, gut, audition, olfaction,
gustation, touch), the rest are reduced-order modules or counts.

## Eyes that see (retina → LGN → V1 → V2/MT/V4 → IT)

`include/biobrain/vision.hpp`, `src/vision.cpp`. Real photographs (45 images,
11 coarse topics, fetched from Wikipedia page thumbnails via
`scripts/fetch_eyes.py` into `data/eyes/*.ppm` with `manifest.jsonl`) are the
input; any P6 PPM image works.

Pipeline per eye/frame:

1. **Retina** (`VisualSystem::retina`): L/M/S cone channels + rod luminance;
   photon catch with spatial light adaptation (local luminance sets gain,
   Weber-like compression); **horizontal cells** (wide low-pass, lateral
   inhibition); **bipolar cells** ON/OFF (centre-surround DoG, 0.7 px centre /
   2.6 px surround); **retinal ganglion cells** (parasol/midget channels,
   rectified centre-surround with transient gain) producing spike counts;
   **ipRGC** melanopsin luminance channel to the SCN; **pupil reflex**
   (constricts with light, dilates with arousal); **blink reflex** on steep
   luminance flashes.
2. **LGN** (`lgn`): relay gain gated by arousal and acetylcholine; during
   NREM sleep (N1–N3) the thalamic gate closes to ~0.1 (vision shut off), REM
   partially reopens it (0.65), drowsy/low-ACh lowers it. Spikes counted.
3. **V1** (`train_v1`, `v1_encode`): 20 simple-cell receptive fields (9×9)
   **learned from the real photographs by Sanger's generalized Hebbian rule**
   on contrast-normalized patches (no labels, no backprop). Every learned
   filter becomes orientation-selective (OSI 0.5–0.95, preferred orientations
   measured from each kernel). The 16×16 retinotopic sheet convolves LGN
   input with each RF, squares/pools into complex-cell energy, normalizes,
   and reports an 8-bin orientation histogram, preferred orientation,
   orientation selectivity index, and trial-averaged orientation vector
   (doubled-angle circular mean). Population orientation estimates track
   grating orientations 0–157.5° within ~20°, and the contrast response is
   monotonic and saturating like cortex.
4. **Dorsal/ventral streams** (`streams`): **V2** contour/angle coherence from
   local orientation variance; **MT/V5** motion from spatio-temporal energy
   correlation across 8 directions (reports velocity, speed, coherence;
   moving dots shift the code rightward, etc.); **V4** colour-opponent
   (L−M, S−(L+M)) and coarse layout; **binocular stereo** via disparity
   correlation between left/right eye images over ±4 px (recovers +2 / −3 px
   shifts — coarse depth); **saliency map** (contrast + energy) with a
   winner-take-all **saccade** target and gaze state; **IT** (`train_objects`,
   `infer_objects`): Hebbian example memory storing one normalized feature
   trace per seen scene (128 orientation-grid + 64 luminance-layout + 192
   colour layout = 384-d), cosine read-out with softmax confidence and
   novelty = 1 − max similarity. Seen scenes are recognised under brightness
   change and small gaze shifts (identity 45/45 in validation with >0.9 self
   cosine vs ~0.57 others), noise is flagged novel, and coarse-topic
   classification is reported honestly (~30% LOO on the 11 noisy topic
   labels, which are encyclopedia subjects, not visual categories).

CLI: `biobrain --see IMAGE.ppm [--eyes DIR] [--report PATH]` runs the whole
pipeline on an image and prints the JSON result (brightness, contrast,
saturation, pupil, blink, ganglion/LGN/V1 spikes, orientation energy, OSI,
motion, depth, colour, label/confidence/novelty, saccade, contour).

In a life (`--life` / `--life-years`), each neural activity chunk picks a
real photograph matching the situation (food at meals, people/animals when
social, screens at the computer, landscapes outdoors, notes/books while
studying, objects during chores), runs the eyes, counts saccades/blinks/
familiar scenes, updates mood with novelty/recognition, and the report's
`vision` block shows scenes seen, familiar count, saccades, blinks, mean
confidence, ganglion spikes, last scene and the list of seen titles.

## Whole-brain physiology (`include/biobrain/neuro.hpp`, `src/neuro.cpp`)

One `NeuroSystem` runs alongside the spiking/mean-field tiers and is stepped
through `NeuroInput` (clock, light, sleep/sleep-pressure, stress, social,
cognitive load, exercise, hunger, pain, ...). It covers:

| system | components modeled | notes |
|---|---|---|
| SCN / circadian clock | phase oscillator + BMAL1/PER2/CRY1 readouts, ipRGC light input, melatonin (pineal), cortisol rhythm, core-temperature cycle | melatonin high at night, cortisol peaks morning, temperature amplitude ~0.4 °C |
| Sleep architecture | N1/N2/N3/REM cycle (90-min ultradian), stage-specific EEG band powers (delta, theta, alpha, sigma spindles, beta, gamma), NREM thalamic gating, REM theta/gamma, glymphatic clearance in N3, adenosine pressure, sleep-loss amyloid accumulation | life reports N1/N2/N3/REM minutes |
| Hypothalamus–pituitary axes | CRH→ACTH→cortisol with feedback; TSH→T3; GHRH→GH (N3 pulse); oxytocin (social), vasopressin (thirst), histamine (wake), endocannabinoid | HPA and SAM tested under stress |
| Sympathoadrenal / autonomic | sympathetic–parasympathetic balance, adrenaline/noradrenaline, heart rate, HRV, baroreflex, blood pressure, respiration rate, RSA, neurovascular coupling (7-region BOLD), interoception | stress raises HR/cortisol and lowers HRV |
| Metabolism | glucose, insulin, glucagon, GLP-1-like satiety via leptin/ghrelin, body fat, lactate, ATP, oxygen, ketone-like fasting switch, temperature | meal → insulin/glucose; exercise → lactate/HR |
| Immune–brain axis | pathogen load, IL-1β/IL-6/TNF-α, microglial activation, fever, sickness behaviour (mood↓/fatigue/social withdrawal), vagal afferents, sleep-enhanced clearance | infection in a life triggers illness + recovery events |
| Blood–brain barrier & CSF | glymphatic/CSF clearance, amyloid-like waste kinetics, BBB transport (module) | clearance tied to N3 |
| Gut–brain axis | enteric nervous system (ENS) activity, gut motility, microbiome diversity, SCFAs, gut serotonin (~95% of body serotonin), vagal signalling | diet fiber and stress shift it |
| Spinal cord & reflexes | muscle spindle Ia → α motor neuron (myotatic stretch reflex), Renshaw/Golgi-type decay, flexor withdrawal, crossed extensor, pain gate control (Aβ touch gates C-fibre pain), CPG gait/breathing (diaphragm) | tendon tap → reflex then decay; brush gates pain |
| Cerebellum | mossy fibres → granule-cell expansion (96 random-feature granule units) → Purkinje weights + mossy collateral → deep nuclei; climbing-fibre error drives LTD-like learning; VOR gain adaptation | motor error falls >3× over training; VOR converges |
| Hippocampus | dentate gyrus pattern separation (sparse k-WTA code over random projection), CA3 auto-associative recurrent attractor (Hebbian outer-product matrix with iterative completion), CA1 output, theta rhythm, sharp-wave ripples in N3 replaying stored patterns | similar inputs decorrelate; partial cue (40% masked) recalls stored pattern; alien pattern not falsely recalled |
| Basal ganglia / reward | 8-action Go pathway with Q-values, softmax selection, eligibility traces, reward-prediction-error update from dopamine | learns the rewarded arm of a bandit |
| Brainstem nuclei | VTA (tonic+phasic DA RPE), LC-NE, raphe 5-HT, ARAS/VLPO wake–sleep flip-flop inputs, PAG (defence/pain), NTS (visceral), area postrema (nausea), superior colliculus (saccade target), vestibular nuclei | drives neuromodulator tones and gating |
| Auditory | outer/middle ear gain, 24-channel cochlear basilar-membrane bandpass (80 Hz–12 kHz), inner-hair-cell transduction, auditory-nerve spikes, tonotopy, ILD + ITD for azimuth | 440 Hz peaks in the 440 Hz band; left/right sources lateralise |
| Olfactory | 400 glomeruli, sparse k-WTA activation over a hash projection of an 8-d odour vector, piriform code | sparse (~4%); same odorant same code, different odorant distinct glomeruli |
| Gustatory | 5 taste modalities → NTS → pleasantness (sweet/umami positive, bitter/sour negative) | |
| Somatosensory | 28 body segments touch/pain maps, receptor adaption, two-point discrimination (fingertip 3 mm, limb 8 mm, trunk 25 mm) | touch gates pain in dorsal horn |
| Vestibular | 3 semicircular canals + 2 otolith organs, cupula dynamics, VOR eye velocity opposite head rotation, gaze angle | canal/otolith + VOR tested |
| Glia | astrocytes (calcium waves, glutamate uptake), microglia (surveillance→activation→cytokines), oligodendrocytes (activity-dependent myelination), ependymal/NG2 | live in NeuroSystem and the brain tiers |
| EEG / fMRI readouts | 6 EEG bands by sleep stage/arousal; 7-region BOLD from neurovascular coupling | both in JSON reports |

### Cell census (human literature numbers)

`NeuroSystem::census()` reports the published human brain scale: **86.1 B
neurons** (cerebral cortex 16.3 B, cerebellum 69 B, rest 0.8 B) and **84.6 B
glia / non-neuronal cells** (cortex 60.8 B, cerebellum 16.1 B, rest 7.7 B;
subtype split into microglia ~4 B, oligodendrocytes ~42 B, astrocytes ~22 B,
ependymal ~0.1 B, NG2 ~6 B, PNS glia ~10.5 B — approximate from the
Azevedo 2009 census and glia-subtype reviews, labelled as approximate), plus
peripheral estimates: enteric ~0.5 B neurons, retina 2.4 M, cochlear hair
cells 30,000, olfactory receptors 12 M, spinal neurons ~0.15 B. Total brain
cells ≈ 170.7 B, matching the published ~171 B figure.

## Integration with the 2026 life

`LifeSim::do_act` calls `run_neuro` every activity chunk (60 s substeps on
focus days, single steps otherwise) with circadian light, sleep state and
hours slept, stress, social, cognitive, exercise, meal and pain inputs.
`NeuroSystem` output feeds the illness events in a life: seasonal infection
risk (winter ×2, stress and sleep debt raise it) → fever, cytokines, sickness
behaviour (mood↓, energy↓), longer sleep, then recovery. Reports include
`neuro`, `neuro_census`, `sleep_architecture` (N1/N2/N3/REM minutes,
infections, fevers) and `vision`.

## Honest limits

- It is a comprehensive *functional* model, not a cell-by-cell reconstruction:
  per system the dynamics are reduced-order (dozens of state variables, not
  millions of molecules/cells), parameter values are literature-informed but
  not fitted to one individual, and some anatomical parts are represented by
  census counts plus a module rather than a full circuit (e.g. the cerebral
  cortex at large remains the tiered mean-field/spiking engine, not a full
  six-layer microcircuit everywhere; deep brain nuclei are modules inside
  `NeuroSystem`).
- 100 B neurons exist as the exact census + mean-field populations; explicit
  spiking cells are bounded by GPU resources (16 M detailed + 166 M LIF by
  the default plan), and eye/V1 sheets are rate-coded neural sheets (with
  spiking readouts) rather than 100 M-cell primaries.
- The visual system runs at 64×64 px with 20 learned V1 filters and an
  example-memory IT; it does real image understanding at the level of
  orientation, contrast, colour, motion, coarse depth, saliency/saccades and
  scene familiarity/recognition, not human object semantics or reading.
- The cognitive/intelligence claims stay the same as before: this is a
  brain-and-organism simulator; adding every organ, eyes on a screen and a
  skill engine does not by itself produce human-level general intelligence.
- Computer use is real on the host (screen capture, SendInput/xdotool mouse
  and keyboard) but action sequences are scripted, not autonomously planned;
  the virtual desktop is a simulated UI, and the skill engine covers its
  listed task families rather than general coding/design/science.

## Using a computer like a person (eyes + hands)

The eyes can also look at a screen: `PcHost::capture_screen` grabs the real
Windows desktop (GDI BitBlt) or a Linux display (import/ffmpeg), and
`--computer-use --pc DIR --pc-desktop --computer-actions ...` feeds every
frame (box-downscaled to 64×64) through the same retina → LGN → V1 → streams
→ IT pipeline while mouse/keyboard actions (move, click, double click,
scroll, key combos, typing) are issued through SendInput / xdotool. In the
training world the same loop runs on a simulated desktop (`VirtualDesktop`) so
a `ComputerAgent` can open editors and terminals, type artifacts with the
keyboard, save, run commands and watch the screen change. What it produces
(code, science reports, websites, brand systems, data reports, writing,
grounded answers) is implemented in `SkillEngine`. Full details and limits:
`docs/computer_use.md`.

This does not change the honesty statement above: screen access and a skill
engine make the model an embodied computer user inside the listed task
families; they do not make it a generally intelligent agent that decides on
its own what to click on an arbitrary desktop.

## Self-model, affect, understanding and the life engine

`src/mind.cpp` adds four functional layers on top of the brain and body:
an affect system (appraisal → 12 emotions → valence/arousal/dominance/mood),
a self-model (20-d self vector, online forward model of its own next state,
efference-copy agency attribution, emotion interpreter, metacognitive
calibration, traits, autobiographical chapters, reflections), an
understanding system (distributional concept vectors, relation graph
extracted from the curated corpus, one-shot teaching, question answering
with explanation and abstention, TinyNet domain classifier) and the life
engine (a TinyNet actor-critic that learns how to spend discretionary time
from self-state and `--values`). Full description and limits:
`docs/mind.md`.

Honest limit, unchanged: these model the *functions* associated with
self-awareness, feeling and understanding (self-prediction, agency,
appraisal, concepts, relations, learned preferences). They are not
phenomenal awareness or human understanding, and the reports state that.

## Voice, chat, persistent memory, and flesh

- **Persistent memory** (`src/memory_store.cpp`): `memory.txt` in
  `--memory DIR` with episodic memories, semantic facts, lexicon, and a
  profile (identity, self-description, feelings, traits, values, skills).
  Life and chat share it; sleep consolidates (merge facts, replay, prune).
  Verified: 8-year life -> chat recalls name, self-description, feelings and
  dated life memories in a later process; taught facts survive restarts.
- **Voice and chat** (`src/speech.cpp`): `--chat` / `--say TEXT` talk to the
  person; intents cover identity, feelings, values, honest self-awareness
  statement, memory recall, teaching facts, grounded questions with
  abstention, and musing; `--voice FILE` / `--speak` produce speech via the
  Windows system voice (SAPI WAV verified, ~400 KB per reply) or a built-in
  formant synthesizer fallback; prosody (rate, pitch, energy, contour) is
  driven by the affect state.
- **Flesh** (`src/flesh.cpp`): lumped tissue model — skin layers, muscle,
  fat, bone, blood, core/skin temperature, perfusion, SpO2, glucose,
  glycogen, ATP, lactate, wound-healing cascade (hemostasis -> inflammation
  -> proliferation -> remodeling), pain/itch/inflammation feeding the affect
  system, growth from birth to 18 and aging decline after 35.
- **Cortex atlas and 500T synapse census**: default 70% of neurons (70B) in
  the cerebral cortex, 516.3T structural synapses (490T cortical);
  `--atlas human` keeps the biological 80% cerebellum ratio.
- **RTX PRO 6000 / Colab**: `--gpu rtx6000pro` profile (96 GB) plans 2.00x
  realtime at 100B / 516T synapses in 9.3 GiB; see `docs/soul.md`.

Honest scope unchanged: these extend behaviour and embodiment (memory,
dialogue, speech output, tissue) inside the simulator; they are not
evidence of consciousness or human-like general intelligence.

## Creating, the room, and a functional global workspace

See `docs/create.md`. `EquationFinder` discovers laws from data (verified on
six lab phenomena and CSVs), `ProgramSynthesizer` synthesizes verified
Python from examples, `Inventor` proposes grounded testable inventions, the
`--room` loop runs days of skill work, discovery, synthesis, invention,
teaching and retention with persistent memory and checkpoints, and
`GlobalWorkspace` implements GWT-like ignition, coalition broadcast,
attention schema and inner-voice metacognitive reporting. None of this is
phenomenal consciousness or human-level creativity; the global workspace is
a functional architecture model and its reports say so.

## On consciousness: indicator battery, not a claim

`docs/awareness.md`: the room report now carries an `awareness` assessment
(20 indicators, leave-one-out causal analysis of workspace modules, an
integration/differentiation phi proxy, a theory scorecard for GWT,
higher-order, attention schema, predictive processing, recurrent
processing, IIT, embodiment and reportability, plus chat reporting of
"What are you attending to?"). It measures functional correlates and
explicitly prints the verdict "no test establishes phenomenal
consciousness; status: unproven and not claimed". Nothing here makes the
system conscious or proves that anything is experienced.
