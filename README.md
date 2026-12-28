# SmolVLA Profiling, Fine-Tuning Efficiency & LIBERO Evaluation

Empirical study of **`lerobot/smolvla_base` (450M VLA + Flow Matching)** covering parameter breakdown, inference latency scaling, Full vs. Frozen-VLM fine-tuning benchmarks, and closed-loop 3D language-conditioned evaluation via **`HuggingFaceVLA/smolvla_libero`**.

## 1. Architecture & Parameter Breakdown
- **Total Parameters**: **`450.0 M`** (VLM truncated to **16 layers**; inference VRAM **`0.93 GB`**)
- **VLM Backbone (`vlm_with_expert.vlm`)**: **`350.17 M` (77.8%)**
- **Action Expert (`lm_expert` + projections & time MLPs)**: **`99.86 M` (22.2%)**

## 2. Flow Matching Inference Latency (`L4 GPU`, `chunk_size=50`, `bs=1`)

| `num_steps` | Latency / Chunk (ms) | Amortized Throughput (Hz) | Output Shape |
| :---: | :---: | :---: | :---: |
| 1 | 75.2 | 665.0 | `(1, 50, 32)` |
| 5 | 197.3 | 253.4 | `(1, 50, 32)` |
| **10 (default)** | **348.2** | **143.6** | `(1, 50, 32)` |
| 20 | 664.2 | 75.3 | `(1, 50, 32)` |
| 50 | 1602.5 | 31.2 | `(1, 50, 32)` |

Follows a tight linear scaling law: **`T(N) ≈ 44 ms (VLM prefill) + 31 ms × N (Action Expert ODE steps)`**.

![SmolVLA Latency](smolvla_latency.png)

## 3. Full Fine-Tuning vs. Frozen VLM (`L4 GPU`, `batch_size=2`, `bf16`)

| Mode | Trainable Params | Peak VRAM | Step Time |
| :--- | :---: | :---: | :---: |
| Full Fine-Tuning | 450.0 M (100.0%) | 4.21 GB | 283.7 ms |
| **Freeze VLM (Action Expert Only)** | **99.9 M (22.2%)** | **2.41 GB (-42.8%)** | **204.7 ms (1.39× faster)** |

Freezing the VLM backbone cuts trainable parameters by ~4.5×, fits fine-tuning inside a **4 GB laptop GPU (RTX 3050 Ti)**, and helps mitigate **catastrophic forgetting** of vision-language grounding.

## 4. LIBERO Spatial Closed-Loop Evaluation (`HuggingFaceVLA/smolvla_libero`)
- Evaluated a language-conditioned 7-DoF Franka Panda manipulation task inside `libero_spatial` (MuJoCo + robosuite, `n=3` episodes), achieving **`33.3%` (1/3)** success on the evaluated task and verifying full language-to-action execution.
