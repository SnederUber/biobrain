# BioBrain — 100B-Neuron Whole-Brain AI Architecture

**BioBrain** is a 100% native, zero-external-LLM synthetic brain built from scratch in **C++20 / CUDA** and **PyTorch**. It combines a human-scale biophysical spiking neural field, a from-scratch MLA/MoE language cortex, a from-scratch `256×256` DiT-UNet generative visual cortex, symbolic & multi-hop neural reasoning, and a live streaming web interface — all engineered to run on a single 24 GB GPU (e.g. NVIDIA L4).

> **Zero External AI:** BioBrain does not call external LLM APIs or load third-party pretrained model weights. All language, reasoning, memory, and visual generation models are trained natively from scratch.

---

## Core Architecture

| Subsystem | Location | Key Capabilities |
|---|---|---|
| **C++20 / CUDA Whole-Brain Core** | `src/`, `include/biobrain/`, `cuda/` | Biophysical Hodgkin-Huxley / spiking dynamics, glial homeostasis, episodic & semantic memory persistence, life/work simulation, CMake + CTest suite. |
| **100B-Neuron HINGF Spiking Cortex** | `scripts/live_cortex.py` | 100B-neuron / 580T-synapse / 99B-glia Hierarchical Implicit Neural-Glial Field (`thalamus`, `pfc_cortex`, `cerebellum`, `basal_ganglia_go`, `hippocampus_ca3`), 65k-engram Hopfield CA3 with InfoNCE contrastive encoder, dopamine/ACh/5-HT neuromodulation, NREM/REM replay, dynamic min-spikes sweeps (`10B`–`1Qd`). |
| **KSM-20B-V3 Native Language Cortex** | `scripts/neural_lang.py` | From-scratch PyTorch Multi-Head Latent Attention (MLA) + Shared/Routed MoE + SwiGLU + RoPE + Multi-Token Prediction (MTP) + Spiking-to-Language Prefix Coupling + native GRPO self-play + `NativeByteBPE` (0% UNK). |
| **VisualFlowCortex V3 (Image Generation)** | `scripts/visual_cortex.py`, `scripts/art_cortex.py` | From-scratch `256×256` Space-to-Depth DiT-UNet with QK-Norm 8-head Flash Self-Attention, SwiGLU FFN, Adaptive CFG, EMA weights, Logit-Normal Rectified Flow, Multi-Scale Sobel edge loss, 36-step Heun ODE, plus 4K/8K/16K lossless output & optional 4-pass brushstroke painter. |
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
Then open `http://localhost:5050` in your browser.

### Optional Environment Variables
- `BIOBRAIN_CKPT_DIR`: Directory for saving/loading checkpoints (default: `/content/drive/MyDrive/BioBrain_Checkpoints` if mounted, else `./checkpoints`).
- `VISUAL_PRIORITY_MODE=1`: Pauses background `KSM-20B` text pretraining so `VisualFlowCortex V3` gets full GPU priority during visual training.

---

## Notes on Weights & Data
- This repository contains **source code only** — personal memory states (`soul/`), private checkpoints, and training image datasets are intentionally excluded.
- When first launched, BioBrain initializes cleanly and trains its language, spiking, and visual cortices continuously from scratch.

## License
Licensed under the [Apache License 2.0](LICENSE).
