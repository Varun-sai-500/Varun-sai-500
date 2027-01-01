# PENDEM VARUN SAI

**AI Systems Engineer** · **Computer Vision** · **High-Performance ML Systems** · **GPU Acceleration**

`Python` · `C++` · `Rust`

Building real-time computer vision and ML inference systems where model performance meets systems engineering — from CUDA kernels and TensorRT pipelines to Rust inference infrastructure and multimodal perception.

**Core:** CUDA · TensorRT · ONNX Runtime · PyTorch · Hugging Face · OpenCV · Kornia

## 🚀 Selected Work

### 🦅 [FalconEye](https://github.com/Varun-Sai-500/FalconEye)
**Multimodal Perception · Real-Time Tracking · GPU-Accelerated Inference**

> Built a modular perception and autonomous-following system that acquires targets via **click, reference image, or text**, combining SAM, CLIPSeg, and DaSiamRPN with a C++ real-time motion controller for NVIDIA Jetson edge deployment.

- **405.75 FPS tracking throughput @ 1080p** with **2.46 ms mean latency** using TensorRT FP16 on an RTX 3090; **3,800+ FPS** pure tracker inference with **0% failure rate**.
- **Built a unified PyTorch → ONNX Runtime → TensorRT backend abstraction**, enabling the same tracking pipeline to move from development to hardware-optimized edge deployment without changing higher-level application logic.
- **Eliminated CPU-GPU transfer overhead** through zero-copy ONNX I/O binding, TensorRT device-pointer binding, preallocated GPU buffers, and explicit CUDA stream synchronization.
- **Designed a full-stack perception-to-control pipeline** spanning SAM/CLIPSeg target acquisition, DaSiamRPN tracking, FastAPI REST/WebSocket services, Qt/PySide6 frontend, and C++ real-time rover motion control.
- **Deployed and profiled on NVIDIA Jetson AGX Xavier**, with Python handling perception and decision logic while latency-sensitive motion control runs independently in C++.

`Python` `C++` `PyTorch` `SAM` `CLIPSeg` `DaSiamRPN` `ONNX Runtime` `TensorRT` `CUDA` `FastAPI` `Qt` `Docker`

### 📹 [Segment and Track Anything](https://github.com/Varun-Sai-500/Segment-and-Track-Anything)
**Video Tracking · Inference Infrastructure · Systems Refactoring**

> Re-engineered **SAM-Track**, adopted as core vision infrastructure in **Follow Anything** by **MIT CSAIL & Harvard SEAS** (IEEE RA-L), into a lightweight, deployment-grade streaming inference pipeline.

- **11.07× faster end-to-end inference (139.90s → 12.64s)** with **100.00% mask parity** (`~2.5e-5` max logit diff) against legacy DeAOT—by patching the `LocalGatedPropagation` attention bottleneck, eliminating redundant video decodes, and dropping per-frame `gc.collect()` / `empty_cache()` thrashing.
- **Re-architected around single-pass SSE streaming**, replacing the blocking two-pass pipeline with a FastAPI + vanilla HTML/CSS/JS stack, bounded VRAM lifecycles, `threading.Event` cancellation, GPU-native rendering, and session-scoped temp outputs.
- **Deleted 19K+ lines of vendored/legacy bloat**—replacing Gradio 3.39, in-repo SAM/Grounding-DINO clones, and 30+ `aot-benchmark` files with thin Hugging Face `transformers` wrappers, pure-PyTorch NMS, and a stateless `R50-DeAOT-L` inference path.
- **Enabled mid-stream dynamic object insertion** with batched multi-object prompting, incremental memory updates, and live 1-indexed mask muting—zero tracker restarts, zero rollbacks.
- **Cut the dependency & deployment footprint to 7 pinned packages** via `uv`, model-level FP16 autocast (CUDA/MPS/CPU), lazy DeAOT loading, automatic Hugging Face Hub checkpoints, and a slim GHCR runtime Docker image.

`PyTorch` `FastAPI` `Hugging Face` `SAM` `Grounding-DINO` `DeAOT` `CUDA` `MPS` `OpenCV` `uv` `Docker`

## Open Source

### ⚡ [Kornia-rs](https://github.com/kornia/kornia-rs)
**Rust · ML Inference · CUDA · Performance Engineering**

> Contributed performance-critical inference and hardware compatibility improvements to the Rust-based Kornia ecosystem.

- **4.47× KV-cache speedup** in SmolVLM decoding by replacing naive `Tensor::cat` with Candle's `KvCache::append`, reducing 8K-token cache update latency from **78.2 ms → 17.5 ms**.
- **Implemented CUDA-accelerated FlashAttention** with automatic CPU/Metal SDPA fallback and BF16/FP32 mixed-precision handling for transformer attention.
- **Architected a unified CUDA device/dtype dispatch layer** across the Kornia-VLM crate with BF16 capability detection and automatic FP16 fallback for pre-Ampere NVIDIA GPUs.

**[View all contributions →](https://github.com/kornia/kornia-rs/pulls?q=is%3Apr+state%3Aclosed+author%3AVarun-sai-500)**
  
`Rust` `Candle` `CUDA` `FlashAttention` `BF16` `FP16` `Metal`

### [AOT-Benchmark](https://github.com/yoxu515/aot-benchmark)
**Inference Infrastructure · Cross-Platform Execution · Computer Vision**

> Sole external core contributor to the benchmark suite accompanying **NeurIPS 2021 & NeurIPS 2022 Spotlight** research.

- **8 merged PRs** implementing repository-wide CPU fallback with centralized device routing, device-aware tensor placement, and fault-tolerant checkpoint/data pipelines.
- **4 approved PRs** delivering an end-to-end video tracking pipeline with automated frame extraction, mask validation, FPS-aware inference, and Apple Silicon **MPS fallback**.
- **Extended CUDA-centric research infrastructure for cross-platform execution**, enabling inference workflows to operate across NVIDIA CUDA, CPU, and Apple Silicon backends.
  
**[View merged PRs →](https://github.com/yoxu515/aot-benchmark/pulls?q=is%3Apr+state%3Aclosed+author%3AVarun-sai-500)** · **[View open PRs →](https://github.com/yoxu515/aot-benchmark/pulls?q=is%3Apr+state%3Aopen+author%3AVarun-sai-500)**

`Python` `PyTorch` `CUDA` `MPS` `Computer Vision` `Video Tracking`

## 🛠️ Technical Focus

| Area | Technologies |
|---|---|
| **Languages** | Python · C++ · Rust |
| **ML / AI** | PyTorch · Transformers · Hugging Face · NumPy · OpenCV · SmolVLM |
| **GPU / Inference** | CUDA · TensorRT · ONNX Runtime · FlashAttention · KV Caching · DLPack · FP16 · BF16 |
| **Systems / Infrastructure** | Linux · Docker · FastAPI · Qt / PySide6 · Git |
| **Computer Vision** | SAM · Grounding-DINO · CLIPSeg · DaSiamRPN · DeAOT |

## 🔭 Current Focus

Continuing to push **FalconEye** toward research-grade real-time perception and
edge inference, with a focus on extracting further performance from the hardware
and improving robustness for long-running autonomous tracking.

`GStreamer` · `Re-segmentation` · `GPU Optimization` · `Edge Inference`



