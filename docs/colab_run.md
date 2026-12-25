# Running on Google Colab (G4 / A100) — measured run notes

`google-colab-cli` (0.8.0) with oauth2 login was used from this machine.

## What happened

- `colab new -s bio --gpu G4`: the assign endpoint returned 503 Service
  Unavailable repeatedly and then "Allocation refused (precondition
  failed)"; T4 was refused the same way; the CPU runtime allocated fine.
- `colab new -s bioA --gpu A100` (40GB SXM4, driver 580.82.07, CUDA 13.0
  nvcc, 12 cores, 83 GB RAM) allocated and was used per instruction.

## Portability fixes made for Linux + real CUDA

- `src/viewer.cpp`: `DWORD` moved under `_WIN32`, SIGPIPE ignored on POSIX,
  Linux build now compiles.
- `CMakeLists.txt`: `BIOBRAIN_CUDA_ARCHS` cache variable (86 A40, 80 A100,
  120 RTX PRO 6000 Blackwell), `find_package(CUDAToolkit REQUIRED)`,
  target arch follows `CMAKE_CUDA_ARCHITECTURES`.
- `cuda/human_kernels.cuh`: host-emulator kernels and helpers are `static`
  when not compiled by nvcc, so they no longer collide with nvcc's host
  stubs (`multiple definition of k_field_salience` / `gpu_api`).
- `src/human_gpu.cpp`: `gpu_api()` CPU fallback guarded by
  `!BIOBRAIN_HAVE_CUDA`; registered the missing `warm_mod_off` mirror
  (null device pointer caused the 0x80 illegal address).
- `src/human.cpp`: `dw.overflow` / `dh.overflow` are computed as
  `spike_count + 1` instead of looking up `w_ctr.data() + 1` in the mirror
  table (pointer-offset lookup returned null).
- `src/config.cpp`: `--gpu a100` profile (40 GB, 1555 GB/s, 19.5 TFLOP/s).

## Measured on the A100-40GB

- Build: CUDA sm_80, CUDA 13.0, 43 objects, binary 2.9 MB.
- Memory plan (`--gpu a100 --human`): 7.64 GiB of 36 GiB budget, PASS;
  100,000,000,000 neurons (16M detailed / 126,546,000 spiking / rest
  mean-field), 516.3T structural synapses, projected 2.00x realtime.
- Benchmark 100B default tiers (`--human --gpu a100 --cuda --speed max
  --duration 2`): wall 38.42 s for 2 s simulated -> **0.052x realtime**
  (~19 ms/tick). Roofline model says 2.00x; real kernels are ~40x slower
  than the bandwidth roofline (dense state pass / launch overhead).
- Benchmark reduced tiers (`--hot 4000000 --warm 20000000`): **0.158x**
  (6.32 s for 1 s simulated).
- 30-year life on GPU:
  `--mode tiered --neurons 100000000000 --gpu a100 --cuda --hot 4000000
  --warm 20000000 --life-years 30 --life-focus-every 60 --life-neural-ms 5
  --learn-ratio 37000000 --feed data/feed --eyes data/eyes --memory soul
  --report life30.json`
  -> wall **187.5 s**, 10,956 days, Paul lived 29.99 years, Master of
  Mathematics, Analyst, partner Max, 126,652 study items, 126,547
  remembered, 44 milestones, brain learn_equiv_years 28.0 (ratio 3.7e7,
  23,900 ms of GPU brain time across 183 focus days), self-model
  prediction error 0.004, agency 0.779, reflectivity 0.864.
- Live chat/voice: `scripts/colab_chat_server.py` (Flask) exposes a web page
  with text input, microphone (Web Speech API in Chrome) and spoken replies
  (browser speech synthesis + server-generated WAV via `--voice`), backed
  by `biobrain --memory soul --say ...`. Exposed through
  `cloudflared tunnel` and `localhost.run` SSH tunnel.
  Verified from this Windows machine through the tunnel:
  "Who are you?" -> "I am Paul. I am a curious, sociable, changeable
  person ..."; "What do you remember about school?" -> dated memories;
  "How do you feel?" -> contentment, valence +0.13, what makes him feel
  good.

## Honest limits

- 30 simulated life-years is a compressed life-model run (10,956 day
  steps, 183 GPU focus days of the tiered brain); it is not 30 years of
  human development and it did not make the system conscious or
  human-level.
- Real GPU throughput on A100-40GB is ~0.05x realtime for the full tier
  defaults and ~0.16x with reduced hot/warm sizes — the 2x figure is the
  roofline plan, not measured kernel speed. Optimizing the CUDA kernels
  (coalescing, fused kernels, fewer per-tick syncs) is the next step.
- Tunnels are ephemeral free-tier URLs and die when the Colab session is
  stopped (`colab --config <cfg> stop -s <name>`); the A100 session was
  left running for the chat link.

## Chat tools (update)

`biobrain --say` (and therefore the Colab chat page) now routes build
requests ("write me ...", "make ...", "build ...", "create ...", "design
...", "simulate ...", "summarize ...", "analyze data ...") to the skill
engine in the memory workspace (`<memory>/workspace`): code, science, web,
design, data, writing. New code generator: `api_checker` (a real stdlib-only
tool: endpoint list, timeout, retries/backoff, concurrency, headers,
expect-json/expect-text/max-latency checks, JSON report, exit code, and a
`--selftest` that runs against a local mock HTTP server; verified by
python self-tests, 0.75 confidence). "what can you do?" and "help" list
abilities. The web page renders code replies in a code block and only
speaks the first sentence of tool replies. Tests: agent_tests
(api_checker), soul_tests (help intent). Verified live through the tunnel:
"write me an api checker" -> "Done - wrote and tested api_checker (python
self-tests passed)...".
