# BioBrain — 100B-Neuron Whole-Brain AI Architecture

**BioBrain** is a 100% native, zero-external-LLM synthetic brain built from scratch in **C++20 / CUDA** and **PyTorch**. It combines a human-scale biophysical spiking neural field, a from-scratch MLA/MoE language cortex, a from-scratch `256×256` DiT-UNet generative visual cortex, symbolic & multi-hop neural reasoning, and a live streaming web interface — all engineered to run on a single 24 GB GPU (e.g. NVIDIA L4).

> **Zero External AI:** BioBrain does not call external LLM APIs or load third-party pretrained model weights. All language, reasoning, memory, and visual generation models are trained natively from scratch.

---

## Core Architecture

| Subsystem | Location | Key Capabilities |
|---|---|---|
| **C++20 / CUDA Whole-Brain Core** | `src/`, `include/biobrain/`, `cuda/` | Biophysical Hodgkin-Huxley / spiking dynamics, glial homeostasis, episodic & semantic memory persistence, life/work simulation, CMake + CTest suite. |
| **100B-Neuron HINGF Spiking Cortex** | `scripts/live_cortex.py` | 100B-neuron / 580T-synapse / 99B-glia Hierarchical Implicit Neural-Glial Field (`thalamus`, `pfc_cortex`, `cerebellum`, `basal_ganglia_go`, `hippocampus_ca3`), 65k-engram Hopfield CA3 with InfoNCE contrastive encoder, dopamine/ACh/5-HT neuromodulation, NREM/REM replay, dynamic min-spikes sweeps (`10B`–`1Qd`). |
| **KSM-20B-V3 Native Language Cortex** | `scripts/neural_lang.py` | From-scratch PyTorch Multi-Head Latent Attention (MLA) with compressed latent KV-cache (`d_kv=512`), single-pass grouped Shared/Routed MoE, SwiGLU, RoPE, Multi-Token Prediction (MTP), Spiking-to-Language Prefix Coupling, batched KL-regularized GRPO self-play, and rank-ordered lossless `NativeByteBPE` (0% UNK). |
| **VisualFlowCortex V5 & V6 (Image Generation)** | `scripts/visual_cortex.py`, `scripts/visual_cortex_v6.py`, `scripts/train_v6.py`, `scripts/art_cortex.py` | From-scratch `V5` (`32M` Cascaded `64×64` DiT-UNet → `256×256` SR) and scalable `V6` (`150M`/`300M`/`500M`/`1B` Cross-Attention Latent DiT + Native 8× KL-VAE + 2D-FFT/Sobel + PatchGAN, cached Stage-2 latents, multi-aspect-ratio 2D RoPE, Guidance Interval CFG, negative prompts & V1/V4 Self-Critic), plus 4K/8K/16K export & optional brushstroke painter. |
| **Native Prefrontal Intent Cortex** | `scripts/intent_cortex.py` | Zero-external-LLM `<0.5ms` semantic prototype intent classifier across 8 cognitive pathways (`art_generation`, `code_automation`, `code_repair`, `math_proof`, `business_marketing`, `writing_essay`, `knowledge_reasoning`, `social_memory`). |
| **Reasoning, Coding & Business Engines** | `scripts/brain_reasoner.py`, `neural_reasoner.py`, `code_synth.py`, `self_repair_agent.py`, `business_engine.py`, `writing_engine.py` | Symbolic algebra/number-theory prover, multi-hop spreading-activation reasoner, autonomous multi-turn Python/C++20 self-repair sandbox, financial/marketing operations, and grounded essay synthesis. |
| **Live Chat & Studio UI** | `scripts/colab_chat_server.py`, `web/index.html` | SSE token streaming, collapsible thought traces, live 3D/HUD telemetry, clipboard image paste & file upload, Firm Knowledge Vault, and Google Drive checkpointing. |

---

## Quickstart

### 1. Build the C++20 Engine
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Live Brain Chat Server
```bash
python3 scripts/colab_chat_server.py
```
Then open `http://localhost:5050` in your browser. The page lives in `web/chat.html`, `web/chat.css` and `web/chat.js`.

### Tests
```bash
python -m unittest discover -s scripts/tests
node --test web/tests/chat.test.js
```

### Optional Environment Variables
- `BIO_CKPT_DIR`: Directory for saving/loading checkpoints (default: `/content/drive/MyDrive/BioBrain_Checkpoints` if mounted, else `./checkpoints`).
- `BIO_HOST`: Address the chat server listens on (default `127.0.0.1`). Any other address requires `BIO_ACCESS_TOKEN`.
- `BIO_ACCESS_TOKEN`: When set, every request needs the key (`?key=` once, then a cookie; or an `X-Bio-Key` header). `scripts/colab_serve.sh` generates one and prints the tunnel URL with it.
- `BIO_TRUST_CHECKPOINTS=1`: Allow loading checkpoints that contain arbitrary pickled objects. Off by default; a checkpoint that fails the safe load is renamed to `*.unloaded-<time>` instead of being overwritten.
- `VISUAL_PRIORITY_MODE=1`: Pauses background `KSM-20B` text pretraining so `VisualFlowCortex` gets full GPU priority during visual training.
- `BIO_VISUAL_ENGINE=auto|v6|v5`: Selects VisualFlowCortex V6 (Native Latent VAE + Cross-Attention DiT) or V5 (`auto` automatically activates V6 when a V6 checkpoint exists in `BIO_CKPT_DIR`).
- `BIO_V6_TIER=150m|300m|500m|1b`: Model size tier for `VisualFlowCortex V6` (default `300m`).

---

## Physical GPU Allocation vs. Effective Scale (Single 24 GB GPU)

Explicitly storing 100B neurons and 580T multi-state synapses in FP16 would require ~4.64 PB of VRAM. BioBrain uses **HINGF (Hierarchical Implicit Neural-Glial Field)** — combining explicit focal spiking neurons with cortical-column population fields — so the entire stack runs on a single 24 GB GPU (~15 GB VRAM):

| Component | Physical GPU Allocation | Effective Modeled Scale |
|---|---|---|
| **Explicit AdEx Spiking Neurons** | `8,388,608` (`2²³`) | High-resolution active focal spiking neurons |
| **HINGF Cortical-Column Modules** | `1,048,576` (`2²⁰`) | `100B`-neuron cortical/cerebellar/subcortical sheet |
| **Multi-State Synapse-Field Entries** | `1,048,576` (`2²⁰`) | `580T`-synapse density (`RRP`, `CaMKII`, spine, myelin) |
| **Glial-Field Entries** | `1,048,576` (`2²⁰`) | `99B`-glia homeostatic/metabolic field (`ATP`, `DA`, `ACh`, `5-HT`) |
| **Hopfield / Engram Address Space** | `16,777,216` (`2²⁴`) | Associative episodic/semantic memory |
| **KSM-20B-V3 Language Cortex** | `229M` physical params | `21.6B` effective MoE capacity (`MLA + SwiGLU + MTP`) |
| **VisualFlowCortex V5** | `32.0M` physical params | Cascaded `64×64` DiT-UNet + `256×256` Conditional SR |

---

## Notes on Weights & Data
- This repository contains **source code only** — personal memory states (`soul/`), private checkpoints, and training image datasets are intentionally excluded.
- When first launched, BioBrain initializes cleanly and trains its language, spiking, and visual cortices continuously from scratch.

## License
Licensed under the [Apache License 2.0](LICENSE).
