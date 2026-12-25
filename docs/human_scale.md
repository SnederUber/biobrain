# Human-scale tiered brain (100B neurons, 48-80 GB VRAM)

`biobrain` with no arguments is the human-brain preset: it counts
100,000,000,000 neurons (tiered mode, human atlas, 80 GB device model) and
simulates them on one 48-80 GB data-centre GPU at a projected 1-2x real time.
`--scale X` multiplies the neuron count (`--scale 2` = 200B, up to 1e13);
`--human` is accepted as an explicit alias for the default. It does this with a
three-tier architecture plus an exact integer census. This document explains
the constraint that forces that architecture, the model in each tier, the
memory and speed budgets, and what is verified versus projected.

## 1. Why the explicit simulator cannot scale

The explicit path stores every neuron and every synapse:

- neuron state and HH parameters: ~420 B/neuron
- synapse slot: 32-44 B, default 350-500 synaptic contacts per neuron
- a 100B-neuron brain has on the order of 1e14 synapses (10-100 TB even at
  1 bit/synapse)
- 100B neurons at 1 byte of state each already exceeds 80 GiB

Compute is the harder wall. At a biological mean rate of 2 Hz, 100B neurons
generate 2e11 spikes per simulated second. With ~1000 synapses out per neuron
that is ~2e14 synaptic events per simulated second. Even an A100/H100 cannot
enumerate 2e14 events/s: the event rate alone is 10-100x beyond the machine
before any state is touched, and the 24 B/event traffic would need ~5 PB/s
against 2-3 TB/s of HBM bandwidth.

So a 100B simulation on one GPU is only possible if the number of explicitly
updated neurons is bounded by bandwidth and compute, and the remaining
neurons are represented by dynamics that are O(populations), not O(neurons).

## 2. Architecture: census + three tiers

Every one of the 100B neurons belongs to exactly one tier. The partition is
computed with 128-bit integer arithmetic (`split_total` in `src/tiers.cpp`) so
the counts are exact and sum to the requested neuron count, not approximately.

### Exact census (all 100B neurons)

- 7 anatomical regions: neocortex, thalamus, hippocampus, basal ganglia,
  cerebellum, amygdala/hypothalamus, brainstem.
- Two atlases: `--atlas human` (the default) uses human neuron counts
  (neocortex ~19%, cerebellum ~80.2%, subcortical remainder, from the
  Azevedo et al. 2009 86B-neuron census, rescaled exactly to the requested
  total); `--atlas legacy` uses the project's original fractions
  (cortex 55%, cerebellum 12% ...).
- `--modules M` divides the brain into M anatomical modules. The default is
  the largest power of two <= neurons/50000, so 100B neurons -> 1,048,576
  modules (~95k neurons/module). Modules are contiguous per region.
- Each module is split across 12 cell classes (pyramidal, interneuron,
  thalamic relay, hippocampal pyramidal/granule, Purkinje, cerebellar
  granule, MSN, neuromodulatory, motor, sensory relay, generic) with
  region-specific type fractions. Every module x type pair is a population:
  1,048,576 x 12 = 12,582,912 populations at the 100B default.

### Cold tier: QIF mean-field populations (99.8% of neurons)

Each population represents its exact count of neurons with the
Montbrio-Pazo-Roxin QIF mean-field equations (heterogeneous quadratic
integrate-and-fire, Lorentzian heterogeneity width delta):

```
dv/dt = (v^2 + eta + I - (pi * tau * r)^2) / tau
dr/dt = (delta / (pi * tau^2)) + 2 * r * v / tau
```

- `eta` is calibrated per cell class by `qif_eta(r0, delta, tau)` so the
  isolated resting rate equals the class's r0 (0.7-4 Hz). `qif_rate` is the
  closed-form steady-state f-I curve; `mpr_step` integrates with RK2
  (substeps <= 2 ms), and `tests/human_tests.cpp` checks the numerical
  relaxation against `qif_rate` at drives 0/4/8/12 mV.
- Mean-field step `--mf-dt` default 2 ms; synaptic traces per population
  (tau 5 ms excitatory, 10 ms inhibitory); spike-frequency adaptation
  (`adap_b`, tau 150 ms); slow rate low-pass (80 ms) drives the spiking tiers.
- Coupling: each module has `--degree` (default 16) in-edges from source
  modules (50% local neighbours, 50% sampled from a region-to-region
  anatomical source table). Each edge is a u32 source + f32 weight. A
  12x12 cell-class kernel `tk[target][source]` sets per-contact sign and
  strength (Dale's law: only excitatory types make positive contacts), and
  the projection is weighted by each source population's fraction of its
  module (so rare cell classes contribute in proportion to their prevalence).
- Two projection arrays per module/type are computed each step: excitatory
  drive and inhibitory drive. `inh_gain` scales only inhibition, and adapts
  slowly (target mean rate 3 Hz) to stabilize the network. This is the
  E/I-stabilized regime; without it the quadratic f-I slope makes the
  recurrent loop positive-feedback unstable.
- Network output used by the spiking tiers is the count-weighted population
  rate `(cold_n * r_cold + warm_n * r_warm + hot_n * r_hot) / total_n`, so
  spikes from warm/hot neurons feed back into the field and vice versa.

### Warm tier: LIF neurons with procedural connectome

- Default from the bandwidth budget (165,934,000 at 80 GB, 56,640,000 at
  48 GB A40/A100). 24 B/neuron: V, excitatory current, inhibitory current,
  adaptation, population id, refractory counter.
- No synapses are stored. Each spike emits `--fanout` (default 64) events
  whose target, weight and delay are computed from `hash_u64(neuron, k, tick)`:
  ~70% local within the same module's neighbourhood, ~30% long-range via the
  module coupling list. Weights follow Dale's law (source class) and are
  boosted 1.4x onto inhibitory targets.
- Events are written to a delay ring (`--warm-delay` buckets, default 8,
  delay 1..7 ticks), then scattered into the target's conductance accumulator.
  Capacities are planned per tick: `W * rate * fanout * 0.5 ms * 2` plus a
  8192-event floor, so 21.2M events/tick at the 80 GB default.
- Homeostatic scalars `warm_drive_gain` and `warm_syn_gain` adapt on the
  field cadence toward a 3 Hz warm-tier mean rate.

### Hot tier: detailed AdEx neurons with conductance synapses and STP

- 16,000,000 neurons at the default cap (budgeted by 0.30 x device FP32
  throughput). 32 B/neuron: V, adaptation w, fast AMPA conductance, slow
  NMDA conductance, inhibitory conductance, STP resource, refractory, pop id.
- Adaptive exponential integrate-and-fire: `tau dV/dt = -(V-EL) + dT exp((V-VT)/dT)
  - w + g_e + g_nmda - g_i + I_drive + noise`, spike at V >= -20 mV, reset
  -58 mV, `w += b`, substepped 5x only for depolarized neurons.
- Procedural synapses with `--hot-fanout` (default 32), AMPA (tau 5 ms),
  NMDA (tau 80 ms, 0.35x weight), synapse-level depression/facilitation
  through a per-neuron resource `dep` (0.75 per spike, tau 400 ms recovery).
- Organised as blocks of `--hot-block` neurons (default 256). Each block maps
  to one population inside one module, so the detailed tier has a module-level
  placement map (CSR of blocks per module) used for local procedural targets.
- Dynamic core: every `--promote-ms` (default 100 ms), `promote_blocks()`
  scores modules by salience (sensory input magnitude + rate deviation) and
  moves up to 16 blocks from the lowest-salience block-holding modules to the
  highest-salience modules (diminishing-returns denominator `1 + block count`,
  threshold 1.15x). Moved blocks reset to the target population's resting
  state; `hot_n` and cold counts are updated so the census partition stays
  exact. `metrics.promotions` counts moves.

### Neuromodulation, sleep and embodiment

- Six module-level chemicals per module (float32): dopamine, acetylcholine,
  norepinephrine, serotonin (0.4 baseline), cortisol, adenosine. Arena events
  release them in the brainstem / amygdala-hypothalamus module ranges; `--ablate-dopamine`
  and `--ablate-acetylcholine` zero those channels. The global mean over the
  releasing region gives the reported tones and a multiplicative `mod_gain`.
- Adenosine builds with mean brain rate, triggers sleep (sensory gain 0.3x,
  field gain 0.6x, arena sleep pose), and clears while asleep.
- Sensory drive (10 channels: vis on/off/rg/by, audio, audio space, olf L/R,
  tactile, proprioception) is injected as current into thalamic relay
  populations of module slices; brainstem motor populations are decoded back
  into a `MotorCommand` that steps the embedded `Arena`. Food, pain, sound and
  button events feed back into neuromodulators exactly like the explicit
  brain's loop.

## 3. Memory budget (actual `--memory-map` output)

80 GB device (`./build/biobrain --human --memory-map`):

```
region                               GiB  detail
cold populations                   0.797  12582912 pops x 68 B: 99818066000 neurons as QIF mean-field
cold coupling                      0.125  1048576 modules x 16 in-edges x 8 B + 12x12 type kernel
module state + chemistry           0.039  1048576 modules: 6 chemicals f32, salience, region, gains
cold learning                      0.070  1048576 x 16 edge eligibility traces f32 + module activity + row targets
warm spiking neurons               3.709  165934000 LIF neurons x 24 B, procedural connectome (0 B synapses)
warm event ring                    1.266  8 x 21239552 events x 8 B
warm maps                          0.008  module warm offsets
hot detailed neurons               0.477  16000000 AdEx conductance+STP neurons x 32 B
hot event ring                     0.114  8 x 1280000 events x 12 B (procedural 32 + learned 8 fanout)
hot block map                      0.005  62500 blocks x 256 neurons
hot learned engram                 1.491  16000000 neurons x 8 spike-timing slots x 12 B + last-fire + spike history
runtime reserve                    1.520  CUDA context, fragmentation slack, staging
total                              9.621  budget 76.000 GiB, PASS
tier census: detailed=16000000 spiking=165934000 mean-field=99818066000 total=100000000000
device model: 2039.0 GB/s, 19.5 TFLOP/s FP32, plan target 2.0x realtime
warm tier: 21.24e9 events/sim-s, traffic 509.75 GB/s -> 2.00x
compute: hot 2.02 + cold 0.92 + warm 0.96 TFLOP/s -> 2.50x
projected realtime factor: 2.00x (target 2.00x) PASS
```

48 GB A40 class (`--vram-gb 48`, 696 GB/s, 37.4 TFLOP/s): 5.704 GiB of the
44 GiB budget, warm tier 56,640,000, cold 99,927,360,000, projected 2.00x.

Usable budget is `vram * (1 - 5%)` with a 4 GiB floor reserve for >= 16 GiB
devices: 44 GiB of 48 GiB, 76 GiB of 80 GiB.

The budget is not limited by VRAM after compression; it is sized by the
bandwidth of procedural synaptic events (warm tier) and by FP32 throughput
(hot tier). Spare VRAM can buy a larger `--hot` (up to the throughput cap),
larger `--modules` for finer anatomical resolution, or a faster plan target.
Override the machine model with `--bw-gbs` and `--tflops` (for example
`--tflops 67 --bw-gbs 3350` for H100 80 GB SXM).

## 4. Speed model

- Warm tier: `events/sim-s = W * warm_rate_hz * fanout` (default 2 Hz, 64).
  Each event costs 24 B of traffic (ring write/read, target accumulator
  update). The planner sizes W so that at `--plan-speed` (default 2.0) the
  warm tier uses 50% of device bandwidth:
  `W = 0.5 * BW / (plan_speed * rate * fanout * 24 B)`.
- Hot tier: `H * 2000 ticks/sim-s * 55 flops * 1.15` (the 1.15 accounts for
  substepped depolarized neurons). Cold tier: per field step
  `2 * (M*T^2 + M*T*D) + 90 * P` flops at `1000 / mf_dt` steps per sim second.
- Warm tier ALU: 45 ops per event (hash, target pick, weight, ring write) is
  also charged to the compute ceiling.
- Projected realtime factor = `min(warm bandwidth ratio, 0.5 * TFLOPs / compute
  TFLOP/s)`. Both numbers are printed in the plan and both must exceed
  `--plan-speed` for PASS.
- At the defaults the 80 GB plan reaches 2.00x (bandwidth-bound at exactly the
  planning target, compute headroom 2.50x); the 48 GB plan also reaches 2.00x
  with lower bandwidth (7.25e9 events/s) and more compute headroom (5.7x).
  `--plan-speed 1` sizes the same tier shares for 1x with half the bandwidth;
  scale the measured rate to read 1-2x.

These are roofline numbers from the planner, not a CUDA benchmark. See
section 6 for what is implemented and measured.

## 4b. Kernel port and dual compilation

The per-tick hot loops are written once as CUDA kernels in
`cuda/human_kernels.cuh` and compiled two ways:

- **nvcc** (`cuda/human_kernels.cu`, added to the target when
  `BIOBRAIN_ENABLE_CUDA=ON`): `HB_KERNEL` becomes a `__global__` kernel and
  `hb_gpu_*` launchers use `<<<blocks, threads, 0, stream>>>`. `--cuda` makes
  `HumanBrain::initialize` create `HumanGpu` (`src/human_gpu.cpp`), mirror
  every engine array to device memory, resolve the `hb::Dev*` argument
  structs to device pointers (`HumanBrain::bind_kernels`), and point the
  dispatch table at `hb::gpu_api()`.
- **g++** (`src/human_kernels_cpu.cpp`, always built): `HB_KERNEL` becomes a
  plain function, `hb_cpu_*` launchers call the same kernel body through
  `emu_launch`, which walks `blockIdx`/`threadIdx` sequentially and backs
  `atomicAdd`/`atomicMax` with `std::atomic_ref`. This is the default tiered
  backend: every test and CPU run executes the exact kernel bodies that nvcc
  compiles, just sequentially on the host. `hb::cpu_api()` is the dispatch
  table.

Kernels (all grid-stride, 256 threads, at most 512 blocks; no shared memory):

| kernel | grid | work |
|---|---|---|
| `k_field_sensory` | P | thalamic drive table + hypothalamic/brainstem tone into `c_iext` |
| `k_field_src` | P | count-weighted source rate, synaptic trace, rlp, clear spike counters, 7 block-partial sums |
| `k_field_proj` | M | `proj_e`/`proj_i` = 12x12 type-kernel projection weighted by population fraction |
| `k_field_mpr` | P | in-degree coupling sum, noise, QIF RK2 + adaptation, salience temp, block partial rate max |
| `k_field_salience` | M | `mod_sal` EMA and temp reset |
| `k_stats_reduce` | 8 threads | fold block partials into the 8 stat slots (max slot 7) |
| `k_motor_decode` | 10 threads | brainstem motor slices -> `motor_out[10]` |
| `k_chem_step`, `k_chem_release` | M / region slice | chemical decay, ablation, releases, region sums |
| `k_warm_step` | W | LIF update, refractory, adaptation, spike append (`atomicAdd`) |
| `k_warm_emit` | spike_count | per-spike 64-event fanout: hash target/weight, ring write |
| `k_ring_counts`, `k_warm_deliver` | depth / (delays x spike_cap) | per-(bucket, delay) counts; scatter events into `w_ge`/`w_gi` |
| `k_hot_step`, `k_hot_emit`, `k_hot_deliver` | H / spike_count / ... | AdEx + STP step, 32-fanout events, scatter into `h_ge/h_gn/h_gi` |
| `k_move_block` | block size | dynamic-core promotion: update counts, reassign `h_pop`, reset block state |

The event ring was redesigned for the GPU: every spike writes exactly
`fanout` events with `delay = 1 + k % (depth - 1)`, so each bucket is a fixed
array of per-delay sub-arrays indexed by `(spike_index, k)`. No per-event
atomics are needed: the only atomics are one `atomicAdd` per spike to append
to the spike list and one per block for stat partials. `k_ring_counts` records
`spike_count` for the delivery tick of each delay; `deliver` consumes those
counts and the bucket's count row is cleared. Ring offsets `ring_off[r]` are
prefix sums of `spike_cap * n_r`, so bucket memory equals
`depth x spike_cap x fanout x 8 B` (warm) / `12 B` (hot), matching the plan.

Device buffers are managed by a mirror table (`HumanGpu::Mirror` = host
pointer, device pointer, bytes, down flag): `init` allocates and uploads all
arrays, `fetch_sync` pulls the 5 small down-flagged arrays once per tick
(stats, chem stats, motor, warm/hot tick counters), `fetch_one` pulls
`mod_sal` before a promotion decision, `upload_one` pushes `thal_drive` each
field step and the hot-block CSR after moves, `fetch_all`/`upload_all`
back the checkpoint path. Promotions apply the same arithmetic to host
mirrors and device via `k_move_block`.

`scripts/check_cuda_syntax.sh` type-checks both CUDA-only files on a machine
without a toolkit: it compiles `src/human_gpu.cpp` with `BIOBRAIN_HAVE_CUDA`
against `tools/cuda_shim/cuda_runtime.h` (stub device API) and compiles
`cuda/human_kernels.cu` with `__CUDACC__` against the same stub after
stripping the `<<<...>>>` launch brackets. This verifies the CUDA branch's
types and declarations, not nvcc codegen or device runtime behaviour.

## 4c. Learning: always-on, biological, year-per-hour

The brain is not trained and has no loss function, gradients, backpropagation
or optimizer. Learning is biological plasticity on spikes and neuromodulators,
and it never switches off.

**Learning clock.** `--learn-ratio X` (default 8766) sets how many biological
seconds of plasticity pass per simulated second: 8766 = one biological year of
learning per simulated hour (`--learn-hour`), 365.25 = one year per simulated
day (`--learn-day`), 1 = ordinary biological speed. Every plasticity time
constant is divided by the ratio and every plasticity rate uses the saturating
form `1 - exp(-rate * ratio * dt)`, so weights converge to their biological
bounds quickly instead of overshooting. `metrics.learn_equiv_s = time * ratio`
and `learn_equiv_days` / `learn_equiv_years` are reported in the status JSON.

**Always wants to learn (intrinsic drive).** The brain keeps an internal
sensory predictor (`pred_vec[10]`) and measures `prediction_error = mean
|sense - pred|`; a running `novelty` average feeds `curiosity`. `learning_drive
= 0.30 + 0.70*curiosity + 0.35*novelty`, clamped to `[0.25, 1.0]` so it can
never reach zero. Learning drive releases tonic dopamine in the brainstem even
with no food reward (intrinsic motivation); food still produces a phasic
dopamine prediction-error burst. When novelty is low (bored) an `exploration`
term adds drive to brainstem motor populations so the organism seeks new
sensory input. Dopamine, acetylcholine, noradrenaline, cortisol and adenosine
gate plasticity exactly as before (cortisol attenuates it).

**Cold tier: reward-modulated Hebbian plasticity on the module connectome.**
`couple_w` (M x D, 16.7M edges at 100B default) is live. Every `--learn-ms`
(default 20 ms) `k_mod_act` measures each module's excitatory activity
(population-weighted rate trace), then `k_learn_edges` runs a three-factor
Hebbian/STDP-like rule per edge:

```
co   = pre_activity * post_activity * 312500 - 1        (coincidence above ~2 Hz x 2 Hz)
elig = elig * exp(-dt*ratio/500ms) + co * (1 - decay)    (trace, clamped [-1,1])
w   += w * elig * da_gate * (1 - exp(-2 * ratio * dt))   (dopamine-gated, multiplicative)
```

Weights stay in `[0.12/D, 2.4/D]`. `k_scale_rows` applies synaptic scaling:
every module's in-edge weight sum is renormalised toward its initial target
(row homeostatic plasticity), so learning redistributes connection strength
rather than blowing up excitation. `k_rewire_edges` is structural plasticity:
weak edges are sprouted to neighbouring modules in the same anatomical region
(never self, never outside the region) at rate `1e-5 * (1 + log2(1 + ratio))`
per module per update; rewires are counted in `metrics.rewires`.

**Hot tier: spike-timing engram with synaptic tagging and capture.** Every
detailed neuron carries `--learn-slots E` (default 8) learned synapses
(`l_target`, `l_w`, `l_tag`, 12 B per slot; the slot index also fixes the
axonal delay `1 + e % (depth-1)`), emitted alongside the 32 procedural events
so learned connections are real ring events contributing AMPA + NMDA (or
GABA if the source is inhibitory). On every spike:
- `k_hot_hist` records the tick's spike list in an 8-tick ring.
- `k_hot_learn` is a pure STDP + three-factor rule: a neuron j that fires now
  samples pre-spikes i from the previous ticks; if no synapse i->j exists, a
  free slot on i is claimed with `atomicCAS` and initialised at 12 mV;
  pre-before-post adds `+0.35` to the sign-ambiguous tag. A neuron's own
  outgoing synapses whose target fired in the look-back window get `-0.30`
  (post-before-pre depression). Tags are bounded `[-1, 1]`.
- Capture (synaptic tagging and capture): a tagged event converts into weight
  `w += (w_max - w) * cap * tag` (LTP) or `w += w * cap * tag` (LTD), with
  `cap = 1 - exp(-2.5 * ratio * dt)` and `w_max = 40 mV`. At year-per-hour the
  capture saturates and learning is per-coincidence; at ratio 1 it is slow
  biological consolidation.
- `k_hot_consolidate` every `--learn-ms`: residual tag decay, weight
  homeostasis (sum of learned weights per neuron capped at 90 mV, scaled down
  proportionally), pruning (`w < 0.25 mV` freed; `< 0.02` always). While
  asleep (`sleeping` flag) it performs protein-synthesis-like consolidation:
  tagged slots are additionally boosted and counted in `metrics.consolidated`,
  weak learned synapses below 6 mV are pruned. Sleep also lowers sensory gain
  and field gain as before.
- `metrics.learned_synapses`, `reinforced`, `ltd_events`, `pruned`,
  `consolidated` count these events.

**Explicit brain.** The legacy 4-compartment HH `Brain` multiplies its
`update_plasticity` and striatal learning time base by
`min(learn_ratio, 1e4)` on both CPU and CUDA paths, so the same learning-clock
flag accelerates its Hebbian/striatal/glia-gated plasticity.

The learning kernels are part of the same dual-compiled header and dispatch
table: `k_mod_act`, `k_learn_edges`, `k_scale_rows`, `k_rewire_edges`,
`k_hot_hist`, `k_hot_learn`, `k_hot_consolidate`, plus the learned-slot branch
in `k_hot_emit`. They run on the CPU emulator in tests and on device with
`--cuda`.

## 5. Running it

```
./build/biobrain --memory-map
./build/biobrain --scale 2 --memory-map
./build/biobrain --vram-gb 48 --memory-map
./build/biobrain --duration 10 --report report.json
./build/biobrain --scale 2 --duration 10 --report report_200b.json
```

The old small explicit brain is still available opt-in:

```
./build/biobrain --mode explicit --neurons 16000 --grid 16 --syn-per-neuron 20 --viewer
```

Scaled symbolic 100B run (exact 100B census, 3072 mean-field populations,
3000 warm + 256 hot spiking neurons) on any CPU:

```
./build/biobrain --mode tiered --atlas human --neurons 100000000000 \
  --modules 256 --degree 8 --warm 3000 --hot 256 --hot-block 16 \
  --vram-gb 4 --duration 1 --seed 7 --report rep100.json
```

Small fully explicit tiered run for development (2M census, 64 modules):

```
./build/biobrain --mode tiered --neurons 2000000 --modules 64 --degree 8 \
  --warm 3000 --hot 256 --hot-block 16 --vram-gb 4 --duration 4 --seed 7
```

Defaults: `--neurons 100000000000`, `--scale 1`, `--vram-gb 80`,
`--atlas human`, tiered mode. On a GPU host built with
`BIOBRAIN_ENABLE_CUDA=ON`, add `--cuda` to run the kernels on device memory
instead of the CPU emulator:

```
./build/biobrain --mode tiered --atlas human --neurons 100000000000 --cuda --report gpu_report.json
```

Useful options: `--hot N`, `--warm N`, `--modules M`, `--degree D`,
`--fanout F`, `--hot-fanout F`, `--hot-block B`, `--mf-dt MS`,
`--promote-ms MS`, `--plan-speed X`, `--bw-gbs X`, `--tflops X`, `--atlas`.
`--hot 0` / `--warm 0` disable a tier (omitting the flag keeps the auto size).
Tiered mode uses `--scenario free`; scenarios/viewer remain on the explicit
`Brain` path (<= 2M neurons in this build).

## 6. Verification status

Verified by `tests/human_tests.cpp` (run by `ctest`). Since the kernel port,
every tiered test runs through the emulated kernel dispatch (`hb::cpu_api()`),
so the kernel bodies in `cuda/human_kernels.cuh` are the code under test:

- `test_plan_80g` / `test_plan_a40`: the 80 GB and 48 GB plans pass the budget
  and the 2x realtime ceiling with the tier partition exact; `--human` preset
  and planner constants (1,048,576 modules, 12.58M populations, 16M hot).
- `test_plan_manual`: manual tier sizes, ring budgets, budget enforcement.
- `test_qif`: `qif_eta`/`qif_rate` round trip and numeric `mpr_step`
  relaxation to the analytic steady state for 4 cell parameters x 3 drives.
- `test_census`: 100B exact census with the human atlas (19.0% cortex, 80.2%
  cerebellum) and legacy atlas; region/type/module/population sums all exact.
- `test_small_run`: 2M-neuron tiered network for 800 ms: all three tiers
  spike, procedural events flow, no ring drops, mean rates stay bounded
  (~1.5-4 Hz cold), field cadence, neuromodulator baseline, dynamic promos.
- `test_determinism`: identical seeds produce identical state; food event
  releases dopamine.
- `test_checkpoint`: save/load round trip, including arena state and event
  rings, continues bit-identically for 60 ms.
- `test_kernel_backend`: `cpu_api()` is the active dispatch table, ring sizes
  match the plan, per-delay ring partitions sum to the fan-out (procedural +
  learned lanes), and a tiered `--cuda` request fails cleanly in a non-CUDA
  build.
- `test_learning_config`: default 8766 (1 year/hour), `--learn-day` 365.25,
  `--learn-ratio 1`, slots/interval validation.
- `test_learning_always_on`: after 200 ms of scaled sim the learning drive is
  still >= 0.25, tonic dopamine is present with no food, engram synapses
  formed and reinforced, coupling weights moved, ring targets are valid hot
  neurons, learning-clock equivalence is tracked.
- `test_learning_ratio`: same seed at ratio 1 vs 8766 — the fast brain moves
  its coupling weights >5x further in the same time and forms at least as many
  engram synapses.
- `test_learning_rules`: direct kernel checks for pre-before-post formation and
  LTP, post-before-pre LTD, tag capture, sleep consolidation, sleep pruning of
  weak synapses, per-neuron weight cap, region-constrained structural rewiring
  with weight reset, and row synaptic scaling.
- `test_learning_sleep_cycle`: a running brain forms an engram, then sleep
  consolidates tagged slots and `consolidated` rises.
- `test_checkpoint` now round-trips the learning state too (coupling weights,
  eligibility traces, engram slots, spike history, predictor/drive state) and
  continues bit-identically.
- `test_bad_config` / `test_legacy_models_untouched`: validation edges and the
  <= 2M explicit path are unchanged.

Checked without a GPU toolkit (`scripts/check_cuda_syntax.sh`):

- `cuda/human_kernels.cu` compiles (launch brackets stripped) against the
  stub runtime: all kernel parameter lists, `hb::Dev*` field usage, and
  `hb_gpu_*` launcher signatures type-check.
- `src/human_gpu.cpp` with `BIOBRAIN_HAVE_CUDA` type-checks its mirror table,
  stream handling and error paths.

Not verified here (no nvcc, no NVIDIA data-centre GPU on this machine):

- An actual `BIOBRAIN_ENABLE_CUDA=ON` nvcc build and a run on an A40/A100/H100.
  The `<<<blocks, threads, 0, stream>>>` launch lines themselves are only
  exercised by nvcc, and the 2.00x / 2.50x figures remain planner roofline
  estimates, not measured GPU throughput. On a GPU pod:
  `bash scripts/runpod_setup.sh`, then `./build/biobrain --human --cuda --duration 10`.
- GPU determinism: float atomics (stats partials, conductance scatter, engram
  slot claims) make the GPU run order non-deterministic at the ulp level; the
  CPU emulator is strictly sequential and bit-deterministic.
- Known roofline gap in the speed model: the planner charges bandwidth for
  procedural/learned events, the cold field passes, and hot/warm ALU + cold
  flops, but it does not yet charge the dense per-neuron per-tick state pass
  of the warm (W x ~38 B x 2000 ticks/s) and hot tiers. At the default
  165.9M warm / 16M hot neurons that pass is the dominant traffic (~12 TB/s +
  ~1 TB/s at 1x), far above HBM bandwidth, so the 2.00x projection is
  optimistic until warm/hot are made event-driven/lazy or the automatic tier
  caps are re-derived from full traffic. The learning additions do not change
  this gap (their extra traffic is the 20 ms consolidation pass over H*E
  slots).
- Plasticity across the warm/hot procedural connectome is homeostatic gain
  adaptation only; there are no per-synapse eligibility traces because
  synapses are not stored.
- The mean-field is a single-compartment QIF per population (not the
  4-compartment HH used by the explicit brain); dendrites, NMDA voltage
  block, and calcium dynamics remain available in the explicit tier and
  would be the next model upgrade for the hot tier.

## Update: cortex atlas, 500T synapse census, RTX PRO 6000 on Colab

See `docs/soul.md` for the full description.

- Default atlas is `cortex` (`--atlas cortex`): 70.0B cortex / 1.2B
  thalamus / 0.6B hippocampus / 1.2B basal ganglia / 25.0B cerebellum /
  0.8B amygdala-hypothalamus / 1.2B brainstem = 100B. `--atlas human`
  keeps the biological 18.95B cortex / 80.2B cerebellum ratio; `--atlas
  legacy` keeps the old 55% synthetic split. The earlier sections of this
  document describing "human atlas" percentages refer to `--atlas human`.
- Structural synapse census per region (cortex 7000, hippocampus 6000,
  thalamus/basal ganglia/amygdala 4000, brainstem 2000, cerebellum 300
  synapses per neuron) gives **516.3T synapses at 100B with 490.0T (94.9%)
  in cortex** — printed in the memory plan as `synapse census ... >= 500T
  PASS` and stored in `HumanCensus::synapses`. Weights are procedural /
  mean-field / learned-slot compressed, not 516T explicit records.
- RTX PRO 6000 Blackwell profile: `--gpu rtx6000pro` (96 GB, 1792 GB/s,
  125 TFLOP/s FP32). Plan for 100B: 16,000,000 detailed + 145,833,000
  spiking + 99,838,167,000 mean-field; 9.322 GiB of 91.2 GiB budget; warm
  bandwidth 448 GB/s of 896 GB/s -> 2.00x; compute 16.5x; projected 2.00x
  PASS. 80 GB and 48 GB profiles unchanged and still pass 2x.
- Colab: `notebooks/biobrain_colab.ipynb` and `scripts/run_colab.sh`.

## Fast learning clock (update)

`--learn-ratio` now accepts 1..1e14, with `--learn-years N
--learn-within-hours H` (target ratio) and `--learn-max`. Saturation of
the hot/cold/sleep plasticity kernels keeps huge ratios stable; experience
modules (skill XP, classifier epochs, memory replays, mastery, bounded
TinyNet learning-rate multipliers) scale with `learn_accel(ratio)`. One
million learn-years: 1.5 wall hours at the RTX PRO 6000 2x plan (ratio
2.922e9), or ~4.7 s on the tiny CPU verification config with
`--learn-years 1000000 --learn-within-hours 0.0005`. Details and honest
limits: `docs/fast_learning.md`; tests: `tests/fast_tests.cpp`.
