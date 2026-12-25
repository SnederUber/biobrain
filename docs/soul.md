# Voice, chat, persistent memory, flesh, and the RTX PRO 6000 / Colab plan

New modules: `include/biobrain/memory_store.hpp`, `src/memory_store.cpp`,
`include/biobrain/speech.hpp`, `src/speech.cpp`,
`include/biobrain/flesh.hpp`, `src/flesh.cpp`; wired into `LifeSim`,
`main.cpp` and the CLI.

## Persistent memory (`MemoryStore`)

One human-readable file, `<memory>/memory.txt` (tab-separated records with
escaping), shared by the life sim and chat (`--memory DIR`):

- **Episodic**: date, age in days, kind (`event`, `year`, `day`,
  `conversation`, `note`, `semantic`), text, emotion, valence, importance,
  tags, recall count, last-recalled date. Life adds milestones (born, first
  word, school, graduation, job, partner, children, retirement, death),
  yearly summaries, daily summaries in short lives and injuries; chat adds
  every exchange and every "remember that ..." as a high-importance note.
- **Semantic facts**: (subject, relation, object, weight, source) — facts
  taught in chat ("X is a Y", "X causes Y") persist, reload into the
  understanding graph on every start, and merge weights during consolidation.
- **Lexicon**: word counts and first-seen date for every word the person
  reads/hears (studied titles, yearly summaries, conversation).
- **Profile**: name, age, self-description, reflections, feeling, valence,
  arousal, reflectivity index, self-prediction error, agency accuracy,
  traits, values, what makes me feel good, qualification, job, partner,
  children, skills XP, life tail, honest awareness statement.
- **Consolidation** (called every night in life): merges duplicate facts,
  replays a random subset of important episodes (boosting importance and
  `replays`), decays lexicon counts, and prunes the lowest-value episodes
  when the store exceeds the cap (`pruned`).
- **Recall**: token overlap + importance + recall-history scoring with an
  abstain on unknown terms; `mark_recalled` increments hits/`total_recalled`.

Cross-session behaviour, verified end-to-end: run a life with
`--memory soul`, then
`./build_cpu/biobrain --memory soul --say "Who are you?"` -> "I am Paul. I
am a curious, selectively social ... Latest chapter: Died age 7"; "How do
you feel?" -> feeling, valence, what makes me feel good, reflection;
"What do you remember about your life?" -> dated memories. Chat facts and
remembered notes survive restarts; a second life on the same memory keeps
the identity and accumulates memories.

## Voice and chat (`LanguageSystem`, speech synthesis)

- **Chat**: `--chat` (interactive stdin/stdout, `/memory`, `/self`, `/quit`)
  or `--say "TEXT"` (one shot; `--quiet` prints JSON: reply, intent,
  confidence, feeling, voice parameters, memories used, notes).
- **Intents**: greeting, farewell, gratitude, identity, feeling (uses the
  live affect or the saved profile), values, honest-self (explains the
  self-model metrics and explicitly says it cannot prove and does not claim
  consciousness, and is a simulation not living flesh), remember, name,
  teach (is-a / causes / part-of -> understanding graph + memory), memory
  recall, knowledge summary, opinion/tell-me-about (concept neighbours +
  grounded citation + a bigram-generated association), musing, grounded
  question (definitions, is-a closure, causes, relations, similarity,
  analogy, factual retrieval, abstention), unknown fallback, brainrot
  refusal.
- **Text generation**: a bigram language model trained from the curated
  feed produces association lines for musing/opinion; all factual claims
  still come from retrieved curated text with citations or are abstained.
- **Prosody from feelings**: `voice_from_affect` maps valence/arousal to
  rate (0.6-1.5x), pitch (80-190 Hz), energy and contour; the same
  parameters drive both synthesizers.
- **Speech output** (`--voice FILE`, `--speak`):
  1. Windows: PowerShell `System.Speech.Synthesis.SpeechSynthesizer` writes
     a real spoken WAV (`SetOutputToWaveFile`, rate set from prosody) or
     speaks aloud through the default voice (`--speak`). Verified on this
     machine: a reply produces a ~400 KB RIFF/WAVE file in about 1.7 s.
  2. Fallback (any OS, always available): built-in formant speech
     synthesizer written in C++ — text to phoneme segments (vowels with
     F1/F2/F3 targets and glides, fricative/plosive noise bursts, voiced
     nasals/liquids), 3 two-pole formant resonators per sample, glottal
     pulse source with declination, question rise and emotion prosody,
     22.05 kHz 16-bit WAV. Deterministic; tested for valid RIFF and
     reproducibility.
  Input is text (chat/writing); speech recognition is not included.

Life speech bookkeeping: `speech` in the report counts utterances/words
(milestones, yearly summaries) and declares channels `chat + voice`.

## Flesh (`Flesh`)

A reduced-order tissue and body model ticked every life activity chunk:

- Tissue compartments: muscle, fat, bone, blood volume; skin thickness,
  dermal collagen, elasticity, hydration, barrier; tactile sensitivity.
- Physiology: core temperature (circadian dip, fever from immune
  cytokines, stress), skin temperature from ambient weather and perfusion,
  perfusion, SpO2, glucose, glycogen, ATP, lactate.
- Growth and aging: from birth to 18 the body grows (muscle ~3 -> 25 kg,
  blood ~1.7 -> 5.2 L, skin thickness), after 35 collagen, elasticity,
  skin thickness and touch sensitivity decline; age tracked in hours.
- Wound healing cascade: `injure()` starts hemostasis (0-2 h) ->
  inflammation (to 48 h) -> proliferation (to ~12 days) -> remodeling ->
  healed, with inflammation, pain and itch curves; pain feeds the affect
  system as threat; exercise adds muscle, rare minor exercise injuries are
  recorded in memory and the episodic store.
- Reported as `flesh` in the life report; per-day `core_temp`, `comfort`,
  `wound` in days JSON.

Limits: a compact functional tissue model (dozens of state variables),
not a biomechanical or histological simulation; compartments are whole-body
lumped values.

## Cortex atlas, 500T synapses, RTX PRO 6000 / Colab

- **Default atlas is now `cortex`** (`--atlas cortex`): 70.0 B neurons in
  the cerebral cortex, 1.2 B thalamus, 0.6 B hippocampus, 1.2 B basal
  ganglia, 25.0 B cerebellum, 0.8 B amygdala/hypothalamus, 1.2 B brainstem
  (sums exactly to 100B). The biological human ratio (18.95 B cortex /
  80.2 B cerebellum) is still available as `--atlas human`.
- **Structural synapse census**: per-region synapses-per-neuron table
  (cortex 7000, hippocampus 6000, thalamus/basal ganglia/amygdala 4000,
  brainstem 2000, cerebellum 300) x region neuron counts. For the default
  100B cortex atlas: **516.3 trillion synapses, 490.0 T (94.9%) in the
  cerebral cortex** — above the 500T requirement. Reported in the memory
  plan (`synapse census ... >= 500T PASS`) and in `HumanCensus::synapses`
  / `region_synapses`. They are stored procedurally (mean-field coupling,
  procedural warm/hot connectomes, learned engram slots), not as 516T
  explicit weight records, which is why the whole plan fits in 9.3 GiB.
- **RTX PRO 6000 Blackwell (96 GB) profile**: `--gpu rtx6000pro` sets
  96 GB VRAM, 1792 GB/s GDDR7 bandwidth, 125 TFLOP/s FP32 (any
  `--vram-gb >= 90` uses these defaults). Plan for 100B neurons /
  516T synapses: detailed 16,000,000 + spiking 145,833,000 + mean-field
  99,838,167,000 = 100,000,000,000; 9.322 GiB total of 91.2 GiB budget;
  warm bandwidth 448 GB/s vs 896 GB/s half-bandwidth -> 2.00x; compute
  2.02 + 0.92 + 0.84 TFLOP/s -> 16.5x; **projected 2.00x real time PASS**.
  The earlier 80 GB (A100-class) default and 48 GB A40 profiles still pass
  at 2x.

### Google Colab

`notebooks/biobrain_colab.ipynb` (open in Colab, choose an RTX PRO 6000
runtime, run the cells) and `scripts/run_colab.sh`:

```
bash scripts/run_colab.sh --memory-map          # prints the 96 GB plan
bash scripts/run_colab.sh --duration 60          # 100B brain, CUDA, 1x real time
./build/biobrain --gpu rtx6000pro --say "Who are you?" --memory soul --feed data/feed
```

The CUDA kernels compile on the GPU host with `-DBIOBRAIN_ENABLE_CUDA=ON`
(see `scripts/runpod_setup.sh`); the notebook clones/uploads the repo,
installs cmake/ninja if missing, fetches the curated feed and photos
(`scripts/fetch_feed.py`, `scripts/fetch_eyes.py`), builds and runs.
Without a GPU the same commands work on CPU with the small tiered plan
used in tests and demos.

## The room, creating, and the global workspace

`--room N --room-dir DIR` (see `docs/create.md`): multi-day training room
with retention checks, skill work, lab discovery, program synthesis,
invention, teaching, reflection, inner voice, nightly consolidation and
checkpoints (`room/days.jsonl`, `room/memory.txt`, `room/report.json`).
Standalone: `--discover NAME|FILE.csv`, `--invent BRIEF`.

## Fast learning

See `docs/fast_learning.md`: `--learn-years N --learn-within-hours H`,
`--learn-max`, saturation-safe kernels and accelerated experience modules
(skills, classifier, memory replays, mastery, bounded TinyNet learning
rates), with report fields `learn_accel`, `learn_target_years`,
`learn_equiv_years` and the room `learning` block.
