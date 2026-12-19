"""
11_quantization_benchmark.py

INT8 quantization of the PatchCore backbone with ONNX Runtime, on MVTec AD `screw`.

PatchCore compares test embeddings with a memory bank of training embeddings, so a quantized backbone
changes both sides of that comparison. Each variant therefore rebuilds its own memory bank through the
same code path and seed, and the FP32 ONNX variant is the control. Calibration uses training images only.

Variants (the primary comparison, chosen before running, is Static MinMax per-channel vs. FP32 ONNX):
    PyTorch                        latency reference only
    FP32 ONNX                      control
    Dynamic UInt8                  weights quantized, activations quantized at run time
    Static MinMax                  QDQ, U8 activations, S8 weights, one scale per tensor
    Static MinMax per-channel      as above, one weight scale per channel
    Static Percentile per-channel  as above, activation ranges from the 99.9th percentile

Reported per variant: model size, image AUROC with a paired bootstrap CI vs. FP32 ONNX, FPR at 95% TPR, pixel
AUROC, embedding cosine similarity vs. FP32, and batch-1 latency at 1 and 4 threads. Latency rounds are
interleaved across variants so that drift in machine speed does not favour any of them.

Coreset selection takes ~18 min per bank at ratio 0.1, so that ratio runs FP32 ONNX and the primary variant only.

Requirements:  pip install onnx onnxruntime
Usage (from the repo root, on an idle machine):
    python notebooks/11_quantization_benchmark.py
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import onnx_patchcore as nb07  # noqa: E402
from stats import fpr_at_tpr, paired_auc_ci  # noqa: E402

from anomalib.models import Patchcore  # noqa: E402

M_TORCH = "PyTorch"
M_FP32 = "FP32 ONNX"
M_DYNAMIC = "Dynamic UInt8"
M_STATIC = "Static MinMax"
M_PRIMARY = "Static MinMax per-channel"
M_PERCENTILE = "Static Percentile per-channel"
ALL_VARIANTS = [M_FP32, M_DYNAMIC, M_STATIC, M_PRIMARY, M_PERCENTILE]
MAP_RES = 128
N_BOOT = 2000


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_tensors(args, model):
    datamodule = nb07.MVTecDataModule(root=Path(args.data_root), category=args.category, train_batch_size=8, eval_batch_size=8, num_workers=0)
    datamodule.setup()

    def preprocess(batch):
        with torch.inference_mode():
            return model.pre_processor(nb07.field(batch, "image")).split(1)

    nb07.set_seed(args.seed)  # the train loader shuffles: same order for every variant
    train = [x.clone() for batch in datamodule.train_dataloader() for x in preprocess(batch)]
    test, labels, masks = [], [], []
    for batch in datamodule.test_dataloader():
        test += [x.clone() for x in preprocess(batch)]
        lbl = nb07.field(batch, "gt_label")
        labels.append(lbl)
        raw_mask = nb07.field(batch, "gt_mask")
        if raw_mask is None:
            m = torch.zeros((len(lbl), 1, MAP_RES, MAP_RES))
        else:
            m = F.adaptive_max_pool2d(raw_mask.float().reshape(len(lbl), 1, *raw_mask.shape[-2:]), MAP_RES)
        masks.append(m)
    return train, test, torch.cat(labels).int().numpy(), torch.cat(masks).bool().numpy().ravel()


# --------------------------------------------------------------------------- #
# Quantization
# --------------------------------------------------------------------------- #
class Calibration(CalibrationDataReader):
    def __init__(self, images: list[torch.Tensor], input_name: str):
        self.items = iter({input_name: x.numpy()} for x in images)

    def get_next(self):
        return next(self.items, None)


def build_variant(name: str, fp32: Path, prepared: Path, out_dir: Path, calibration: list[torch.Tensor]) -> Path:
    if name == M_FP32:
        return fp32
    path = out_dir / (name.lower().replace(" ", "_").replace("-", "_") + ".onnx")
    if name == M_DYNAMIC:
        quantize_dynamic(str(prepared), str(path), weight_type=QuantType.QUInt8)
        return path
    method = CalibrationMethod.Percentile if name == M_PERCENTILE else CalibrationMethod.MinMax
    quantize_static(
        str(prepared),
        str(path),
        Calibration(calibration, "image"),
        quant_format=QuantFormat.QDQ,
        per_channel=name != M_STATIC,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=method,
        extra_options={"CalibPercentile": 99.9} if name == M_PERCENTILE else None,
    )
    return path


def build_bank(pm, embed, train: list[torch.Tensor], ratio: float, seed: int, cache: Path | None) -> torch.Tensor:
    if cache is not None and cache.exists():
        return torch.load(cache)
    pm.embedding_store.clear()
    for x in train:
        pm.embedding_store.append(pm.reshape_embedding(embed(x)))
    nb07.set_seed(seed)
    pm.subsample_embedding(ratio)
    pm.embedding_store.clear()
    bank = pm.memory_bank.clone()
    if cache is not None:
        torch.save(bank, cache)
    return bank


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(pm, embed, test: list[torch.Tensor], output_size) -> tuple[np.ndarray, np.ndarray]:
    scores, maps = [], []
    for x in test:
        score, grid = nb07.knn_stage(pm, embed(x))
        scores.append(score.flatten())
        maps.append(F.interpolate(nb07.map_stage(pm, grid, output_size).reshape(1, 1, *output_size), size=(MAP_RES, MAP_RES), mode="bilinear", align_corners=False))
    return torch.cat(scores).numpy(), torch.cat(maps).numpy().ravel()


def measure_latency(variants: dict, pm, test, output_size, threads: int, args) -> dict:
    """Interleaved rounds: per-call times of every variant are pooled across rounds."""
    torch.set_num_threads(threads)
    sessions = {name: v["make_embed"](threads) for name, v in variants.items()}
    embeddings = [sessions[M_FP32](x) for x in test[:32]]
    grids = [nb07.knn_stage(pm, e)[1] for e in embeddings]
    times = {name: {"backbone": [], "full": []} for name in variants}
    stages = {"knn": [], "anomaly_map": []}

    for _ in range(args.rounds):
        for name, v in variants.items():
            embed = sessions[name]
            pm.memory_bank = v["bank"]

            def full(x, embed=embed):
                _, grid = nb07.knn_stage(pm, embed(x))
                return nb07.map_stage(pm, grid, output_size)

            times[name]["backbone"].append(nb07.time_calls(embed, test, args.warmup, args.runs))
            times[name]["full"].append(nb07.time_calls(full, test, args.warmup, args.runs))
        pm.memory_bank = variants[M_FP32]["bank"]
        stages["knn"].append(nb07.time_calls(lambda e: nb07.knn_stage(pm, e), embeddings, args.warmup, args.runs))
        stages["anomaly_map"].append(nb07.time_calls(lambda g: nb07.map_stage(pm, g, output_size), grids, args.warmup, args.runs))

    out = {}
    for name, t in times.items():
        out[name] = {**nb07.summarize(np.concatenate(t["backbone"]), "backbone"), **nb07.summarize(np.concatenate(t["full"]), "full")}
    out["stages"] = {f"{k}_p50_ms": round(float(np.percentile(np.concatenate(v), 50)), 2) for k, v in stages.items()}
    return out


# --------------------------------------------------------------------------- #
# One coreset ratio
# --------------------------------------------------------------------------- #
def run_ratio(args, ratio: float, model, train, test, y, gt, onnx_dir: Path, fp32: Path, prepared: Path) -> list[dict]:
    print(f"\n=== coreset ratio {ratio} ===", flush=True)
    pm = model.model
    net = nb07.EmbeddingNet(pm).eval()
    names = ALL_VARIANTS if ratio == min(args.ratios) else [M_FP32, M_PRIMARY]
    output_size = test[0].shape[-2:]

    def torch_embed(threads):
        torch.set_num_threads(threads)

        def embed(x):
            with torch.inference_mode():
                return net(x)

        return embed

    variants, accuracy = {}, {}
    probe = test[:16]
    for name in names:
        path = build_variant(name, fp32, prepared, onnx_dir, train[: args.calib_images])

        def make_embed(threads, path=path):
            sess = nb07.make_session(path, threads)
            return lambda x: torch.from_numpy(sess.run(None, {"image": x.numpy()})[0])

        embed = make_embed(args.threads)
        cache = None if args.smoke else args.cache_dir / f"bank_r{ratio}_{path.stem}_seed{args.seed}_n{len(train)}.pt"
        print(f"  {name}: building memory bank...", flush=True)
        bank = build_bank(pm, embed, train, ratio, args.seed, cache)
        pm.memory_bank = bank
        scores, maps = evaluate(pm, embed, test, output_size)
        accuracy[name] = {"scores": scores, "pixel_auroc": roc_auc_score(gt, maps)}
        variants[name] = {"make_embed": make_embed, "bank": bank, "path": path}
        print(f"  {name}: image AUROC {roc_auc_score(y, scores):.4f}, pixel AUROC {accuracy[name]['pixel_auroc']:.4f}", flush=True)

    reference = variants[M_FP32]["make_embed"](args.threads)
    ref_probe = [reference(x).flatten(1) for x in probe]
    acc_meta = {}
    for name in names:
        s = accuracy[name]["scores"]
        embed = variants[name]["make_embed"](args.threads)
        cos = min(F.cosine_similarity(ref_e, embed(x).flatten(1)).item() for ref_e, x in zip(ref_probe, probe))
        meta = {
            "model_mb": round(variants[name]["path"].stat().st_size / 1e6, 2),
            "memory_bank_rows": int(variants[name]["bank"].shape[0]),
            "image_auroc": round(roc_auc_score(y, s), 4),
            "fpr_at_95tpr": round(fpr_at_tpr(y, s), 4),
            "pixel_auroc": round(accuracy[name]["pixel_auroc"], 4),
            "min_cosine_vs_fp32": round(cos, 5),
        }
        if name != M_FP32:
            base = accuracy[M_FP32]["scores"]
            low, high = paired_auc_ci(y, s, base, seed=args.seed, n_boot=N_BOOT)
            meta |= {
                "auroc_diff_vs_fp32": round(roc_auc_score(y, s) - roc_auc_score(y, base), 4),
                "diff_ci_low": round(low, 4),
                "diff_ci_high": round(high, 4),
                "ci_excludes_0": bool(low > 0 or high < 0),
            }
        acc_meta[name] = meta

    latency_variants = {M_TORCH: {"make_embed": torch_embed, "bank": variants[M_FP32]["bank"]}, **variants}
    latency = {t: measure_latency(latency_variants, pm, test, output_size, t, args) for t in args.latency_threads}

    rows = []
    for name in [M_TORCH, *names]:
        for threads in args.latency_threads:
            row = {"coreset_ratio": ratio, "variant": name, "threads": threads, **latency[threads][name], **latency[threads]["stages"]}
            if name != M_TORCH:
                row |= acc_meta[name]
            rows.append(row)
    for row in rows:
        base = next(r for r in rows if r["variant"] == M_FP32 and r["threads"] == row["threads"])
        row["backbone_speedup_vs_fp32"] = round(base["backbone_p50_ms"] / row["backbone_p50_ms"], 2)
        row["full_speedup_vs_fp32"] = round(base["full_p50_ms"] / row["full_p50_ms"], 2)
    return rows


def plot_quantization(df: pd.DataFrame, path: Path) -> None:
    r0 = df["coreset_ratio"].min()
    sub = df[df["coreset_ratio"] == r0].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)

    # Panel 1: Backbone & full-pipeline latency across variants (4 threads vs 1 thread)
    ax = axes[0]
    t_max = sub["threads"].max()
    g = sub[sub["threads"] == t_max].reset_index(drop=True)
    y_pos = np.arange(len(g))
    ax.barh(y_pos - 0.18, g["backbone_p50_ms"], height=0.35, color="#2980b9", label=f"Backbone p50 ({t_max} thr)")
    ax.barh(y_pos + 0.18, g["full_p50_ms"], height=0.35, color="#85c1e9", label=f"Full pipeline p50 ({t_max} thr)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(g["variant"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Batch-1 CPU latency, p50 (ms)")
    ax.set_title(f"CPU Latency by Quantization Variant (coreset r={r0})", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="x", alpha=0.3)

    # Panel 2: Accuracy vs Model Size & Embedding Fidelity
    ax2 = axes[1]
    acc = g[g["variant"] != M_TORCH].reset_index(drop=True)
    x_pos = np.arange(len(acc))
    colors = ["#2c3e50" if v == M_FP32 else "#27ae60" if "per-channel" in v else "#e67e22" for v in acc["variant"]]
    ax2.bar(x_pos, acc["image_auroc"], width=0.55, color=colors, alpha=0.88)
    for i, r in acc.iterrows():
        ax2.text(
            i,
            r["image_auroc"] + 0.004,
            f"{r['image_auroc']:.3f}\n({r['model_mb']:.1f} MB)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([v.replace(" ", "\n") for v in acc["variant"]], fontsize=8.5)
    ymin = max(0.4, float(acc["image_auroc"].min()) - 0.06)
    ax2.set_ylim(ymin, min(1.03, float(acc["image_auroc"].max()) + 0.05))
    ax2.set_ylabel("Image AUROC")
    ax2.set_title(f"Detection Accuracy & ONNX Size (coreset r={r0})", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/mvtec")
    p.add_argument("--category", default="screw")
    p.add_argument("--layers", nargs="+", default=["layer2", "layer3"])
    p.add_argument("--ratios", nargs="+", type=float, default=[0.01, 0.1])
    p.add_argument("--threads", type=int, default=4, help="threads for bank building and accuracy")
    p.add_argument("--latency-threads", nargs="+", type=int, default=[1, 4])
    p.add_argument("--calib-images", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("results/quantization"))
    p.add_argument("--cache-dir", type=Path, default=Path(".cache/quantization"))
    p.add_argument("--smoke", action="store_true", help="quick pipeline check on a few images, no caching")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    nb07.set_seed(args.seed)
    model = Patchcore(backbone="resnet18", layers=args.layers).cpu().eval()
    train, test, y, gt = load_tensors(args, model)
    if args.smoke:
        keep = np.r_[0:20, len(test) - 20:len(test)]
        n_map = gt.size // len(test)
        gt = np.concatenate([gt[i * n_map : (i + 1) * n_map] for i in keep])
        test, y, train = [test[i] for i in keep], y[keep], train[:16]
        args.calib_images, args.runs, args.warmup, args.rounds = 8, 3, 1, 1

    onnx_dir = args.cache_dir / "onnx"
    onnx_dir.mkdir(exist_ok=True)
    fp32 = onnx_dir / "fp32.onnx"
    nb07.export_onnx(nb07.EmbeddingNet(model.model).eval(), test[0].clone(), fp32)
    prepared = onnx_dir / "fp32_prepared.onnx"
    quant_pre_process(str(fp32), str(prepared))

    rows = []
    for ratio in args.ratios:
        rows += run_ratio(args, ratio, model, train, test, y, gt, onnx_dir, fp32, prepared)
    df = pd.DataFrame(rows)
    csv_name = "quantization_results_smoke.csv" if args.smoke else "quantization_results.csv"
    df.to_csv(args.out / csv_name, index=False)
    if not args.smoke:
        plot_quantization(df, args.out / "quantization_summary.png")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
