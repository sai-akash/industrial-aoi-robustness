# VLMs & Foundation Models for Industrial AOI: Few-Shot Detection, Robustness & CPU Efficiency

[![CI](https://github.com/sai-akash/industrial-aoi-robustness/actions/workflows/ci.yml/badge.svg)](https://github.com/sai-akash/industrial-aoi-robustness/actions/workflows/ci.yml)

An evaluation of how vision-language models, foundation models and conventional anomaly detectors perform under three constraints of real inspection lines: very little training data, changing image quality, and CPU-only deployment.

**The problem.** A new automated optical inspection (AOI) line may have only a handful of images of good parts, must find small defects, and can degrade when lighting or sensors change.

**What I did.** I compared six models (PatchCore, PaDiM, AnomalyDINO, WinCLIP, Qwen2-VL, SmolVLM) on MVTec AD—deep-diving on unaligned `screw` and testing generalization on aligned `transistor` and textured `tile`—measured where they fail using paired statistical tests, optimized CPU inference with coreset pruning and FP32/INT8 ONNX Runtime, and traced a gap against a published paper to a bug in a third-party library.

## Camera setup advisor

Start **before training**. Can a camera sample a 0.2 mm scratch on a moving bracket? Which light should you try first, and how will you check whether it helps?

From the repository root with Python 3.12, install the advisor with pretrained vision support. No LLM key is required. Model weights download on first use.

```bash
python -m venv .env
source .env/bin/activate
python -m pip install -r requirements-advisor-ai.txt
streamlit run advisor_app.py
```

In **04 Captures**, select WinCLIP for a single photo or use a separate bank of known-good photos for PatchCore or AnomalyDINO. Review the anomaly heatmap and lighting trial before confirming measurements. For the lightweight offline workflow install only `requirements-advisor.txt` and select **Scratch screen only**. See the [model guide](docs/advisor.md#pretrained-inspection).

Open **Candidates** with the [example brief](advisor/example.json). Compare B at 5.12 px across the scratch with C at 6.83 px. Reduce the width to 0.05 mm under **Requirements** to see why no available layout passes. Restore 0.2 mm and compare dark field and a dome on the bench. Example equipment, prices and timings are assumptions.

![Interactive optical planning view](docs/layout.png)

```mermaid
flowchart LR
  A[Task JSON and controls] --> B[Pydantic checks]
  B --> C[Optics and timing]
  B --> D[Lighting trials]
  C --> E[Filter and rank]
  D --> F[Engineering advisor]
  E --> F
  F --> G[Plotly layout and bench plan]
  G --> H[OpenCV capture analysis]
  H --> L[Pretrained inference and anomaly heatmaps]
  L --> F
  F --> I[JSON report and capture archive]
  F --> J[Optional model selection]
  J --> K[Verify against shortlist]
  K --> I
```

[Engineering guide, scenario results and physical protocol](docs/advisor.md) · [Requirements screen](docs/requirements.png) · [Automated checks](tests/test_advisor.py)

**Limitations.** Planar coverage and thin-lens estimates require mechanical and optical confirmation. Sampling alone cannot establish defect visibility. Cylinders and complex shapes require additional geometry. Physical trials and live LLM comparisons are pending. The historical MVTec results below concern a separate dataset.

## Key Results

| Result | Evidence | Setting |
|:---|:---|:---|
| **Cold start across 3 product regimes** | 1-shot AUROC: `screw` 0.845 vs. 0.464, `transistor` 0.902 vs. 0.691, `tile` 0.998 vs. 0.942 (all 95% CIs exclude 0) | AnomalyDINO-S (+rot8 on objects) vs. PatchCore R18, 10 paired draws |
| **Detection with no training images** | 0.833 image AUROC on `screw`, vs. 0.697 for WinCLIP (+0.136, 95% CI [+0.014, +0.251]); 0-shot CLIP reaches 0.888 on `transistor` and 1.000 on `tile` | Qwen2-VL-2B Yes/No log-odds (9.4 s/img) and Single-pass CLIP (0.20 s/img), 14 threads |
| **Full data still matches or wins** | Full-shot PatchCore reaches 0.969 (`screw`), 0.989 (`transistor`), 0.986 (`tile`); beats best 16-shot model on `screw` by +0.064 (95% CI [+0.010, +0.125]) | No coreset pruning, paired bootstrap over test images |
| **CPU pruning + INT8 ONNX speedup** | Coreset 0.25 → 0.01 cuts latency 7.5× (331 → 44 ms, bank 25× smaller); per-channel INT8 cuts backbone 2.44× vs. FP32 ONNX (5.0× vs. PyTorch) and size 3.9× (11.1 → 2.9 MB) with no AUROC loss | ResNet-18 PatchCore, 256 px, batch 1, 4 threads, interleaved timing |
| **Library bug found and fixed** | Zero-shot localization 0.586 → 0.914 pixel AUROC on `screw` (paper: ~0.90) | anomalib 2.7.0 + open_clip_torch 3.3.0, [reproducer included](scripts/repro_winclip_window_bug.py) |

These numbers come from separate experiments, so they are not one directly comparable benchmark. Test hardware: Intel Core Ultra 5 125H, 16 GB RAM, no GPU.

![Few-shot accuracy, robustness and latency](results/foundation_fewshot/foundation_fewshot_summary.png)

![VLM judges vs. few-shot detectors](results/vlm/vlm_summary.png)

![Multi-category few-shot generalization across screw, transistor and tile](results/multicategory/multicategory_summary.png)

## What I Built

- **Area-scan camera & motion-blur calculator.** [`src/camera_setup.py`](src/camera_setup.py) and [`scripts/camera_setup.py`](scripts/camera_setup.py) compute spatial resolution, pixels per defect (both on the native sensor and after resizing to the detector's 256 px input), thin-lens working distance, the longest exposure $t_{\max}$ that keeps motion blur within a target pixel limit for moving parts, and the continuous frame-rate / latency budget.
- **Modular evaluation package & unit tests.** Reusable library modules in [`src/`](src/) (camera optics, seeded optical degradations, vectorized Mann-Whitney paired bootstrap, precomputed distance cubes, 3-stage ONNX PatchCore pipeline, and WinCLIP patch), packaged via [`pyproject.toml`](pyproject.toml) and verified by an 18-test dataset-free [`tests/`](tests/) suite in CI.
- **Few-shot & multi-category benchmark.** Every model scores against the same 10 nested random reference draws for 0–16 images plus a full-data run across unaligned objects (`screw`), aligned components (`transistor`), and surface textures (`tile`). Features are cached once per image, and `--selfcheck` confirms exact numerical parity with anomalib.
- **VLM anomaly judge.** A single forward pass turns a yes/no question into a continuous score, the log-odds of "Yes" vs. "No", so AUROC needs no threshold.
- **Statistical evaluation.** Paired bootstrap confidence intervals, multi-seed spread, per-defect analysis, and a disjoint held-out split for threshold calibration.
- **CPU & INT8 quantization optimization.** Memory-bank pruning, per-stage latency profiling, and FP32 + static/dynamic INT8 ONNX Runtime backbone quantization (with each quantized variant rebuilding its own memory bank and interleaved timing rounds).
- **Library debugging.** Found that anomalib's WinCLIP gave all 365 window crops the same embedding because of a tensor-layout mismatch with OpenCLIP, then wrote a patch and a [minimal reproducer](scripts/repro_winclip_window_bug.py).

## Key Insights

- **Pose augmentation tracks physical pose uncertainty.** On free-rotating `screw`, 8-angle rotation augmentation (`+rot8`) gained PatchCore +0.18 AUROC at 16 images (`[+0.14, +0.22]`). On strictly upright `transistor`, that gain vanished at 16 images (`-0.01`, n.s.) and slightly lowered pixel localization (`0.950 → 0.938`), while on stationary `tile` texture a single unrotated image already gave PatchCore 0.942 AUROC (and DINOv2 / CLIP 0.998).
- **PCA foreground masking breaks localization on full-frame textures.** AnomalyDINO hit 0.998–1.000 image AUROC on `tile`, but its pixel AUROC dropped to 0.68 (vs. 0.95 for Single-pass CLIP) because PCA masking discards half of a background-free texture as "background".
- **Foundation models are a cold-start tool, not a universal replacement.** They dominate at 1–4 images across all three categories, while full-data PatchCore remains faster on CPU (33 ms vs. 255 ms) and wins on `screw`.
- **A VLM's ranking is useful; its literal answers are not.** Qwen2-VL said "Yes" to only 6% of defective screws, and showing it a good reference image lowered its AUROC to 0.760.
- **Prompt wording was not a useful lever.** No prompt set significantly beat the default, and prompts naming specific defects cut zero-shot localization from 0.91 to 0.37–0.63.
- **Sensor noise is the bigger risk.** Noise at σ=10 cost full-data PatchCore 0.27 AUROC. For brightness, the first significant drop appeared at ±40%; at ±30% no drop was detected, which is not proof that ±30% is safe.
- **Static per-channel INT8 works; dynamic UInt8 backfires on CNNs.** Per-channel static QDQ INT8 kept embedding cosine similarity ≥ 0.983 (vs. 0.910 per-tensor), preserved AUROC (`0.959` vs. `0.944` FP32 ONNX), and cut backbone latency 2.44× (`44.9 → 18.4 ms`). Dynamic UInt8 was 1.6× *slower* than FP32 (`72.7 ms`) due to per-layer runtime activation range computation—and once static INT8 shrinks the backbone to 18% of runtime, kNN + map generation dominate (Amdahl's law).

## Limitations

- Multi-category testing covers three representative MVTec AD regimes (`screw`, `transistor`, `tile`) rather than all 15 categories; optical robustness and VLM judge sweeps were run on `screw` only.
- Latency was measured on a laptop CPU, not on embedded industrial PCs or ARM SoCs.
- My `screw` reproductions score below the papers on image-level detection: WinCLIP 0.70 vs. 0.83 at zero-shot, and AnomalyDINO 0.84 vs. 0.93 at one-shot (I used 448 px; the paper's table uses 672 px). The WinCLIP gap is unexplained.
- Qwen2-VL's one-shot result uses a single reference draw because of its CPU cost, and only one question wording was tested.

## Quick Start

```bash
pip install -e ".[dev]"   # or: pip install -r requirements.txt
```

Run the dataset-free unit test suite (~4 seconds), the camera-setup / motion-blur exposure calculator, and the WinCLIP bug reproducer:

```bash
python -m unittest discover -s tests -v
python scripts/camera_setup.py --fov-mm 40 --sensor-px 1024 --defect-mm 0.5 --speed-m-s 0.8 --max-blur-px 1.0 --plot
python scripts/repro_winclip_window_bug.py
```

Run the few-shot and multi-category benchmarks with MVTec AD at `data/mvtec`:

```bash
python notebooks/09_foundation_models_fewshot.py
python notebooks/12_multicategory_generalization.py
```

Commands for every experiment are in the [technical report](results/TECHNICAL_REPORT.md#7-setup--reproducible-execution).

## Detailed Results

- **[Technical report](results/TECHNICAL_REPORT.md):** environment, robustness tables, PatchCore vs. PaDiM, per-defect analysis, CPU and ONNX profiling, few-shot and VLM results, and the repository structure.
- **[Few-shot and VLM write-up](results/foundation_fewshot/RESULTS.md):** all model tables, comparison with published numbers, and details of the WinCLIP bug.

## Author

**Sai Akash Agasthiraju Seshachalam**  
M.Sc. Autonomy Technologies, FAU Erlangen-Nürnberg  
[GitHub Profile](https://github.com/sai-akash)
