"""
12_multicategory_generalization.py

Multi-category generalization of few-shot anomaly detection and pose augmentation across
three structurally distinct MVTec AD inspection regimes:
  1. `screw`      — free-rotating unaligned object (320 train / 160 test)
  2. `transistor` — strictly aligned electronic component (213 train / 100 test; includes `misplaced`)
  3. `tile`       — isotropic stochastic surface texture (230 train / 117 test)

Tests two hypotheses across product geometries using the same 10-seed nested reference draws
and 1,000-resample paired bootstrap confidence intervals:
  H1 (Cold-start foundation advantage): Foundation features (DINOv2, CLIP) outperform
      ImageNet ResNet-18 PatchCore at k = 1..4 on object categories, whereas stationary
      surface textures (`tile`) already supply hundreds of representative patches from k = 1.
  H2 (Pose-coverage boundary condition): 8-angle rotation augmentation (`+ rot8`) gives large
      gains on free-rotating parts (`screw`), is redundant on isotropic textures (`tile`),
      and hurts or gives no gain on strictly oriented components (`transistor`) where rotated
      normal features excuse orientation/misplacement anomalies.

Usage:
    python notebooks/12_multicategory_generalization.py
    python notebooks/12_multicategory_generalization.py --plot-only
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from anomalib.models import AnomalyDINO, Patchcore, WinClip
from anomalib.models.image.winclip.utils import class_scores
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from distance_cubes import cos_cube, score_dino, score_pc  # noqa: E402
from fewshot import (  # noqa: E402
    COLORS,
    DINO_RES,
    M_DINO,
    M_DINO_ROT,
    M_PC,
    M_PC_ROT,
    M_SP,
    MAP_RES,
    N_SEEDS,
    PC_RES,
    dino_cubes,
    load_datasets,
    pc_cubes,
    reference_sets,
    u8_to_float,
)
from stats import boot_seed_mean_auc, ci, image_metrics, pixel_auroc  # noqa: E402

CATEGORIES = ["screw", "transistor", "tile"]
CATEGORY_TITLES = {
    "screw": "screw (Unaligned Rotating Object)",
    "transistor": "transistor (Aligned Component)",
    "tile": "tile (Isotropic Surface Texture)",
}
K_EVAL = [1, 4, 16]
MODELS = [M_PC, M_PC_ROT, M_DINO, M_DINO_ROT, M_SP]


def cached(path: Path, fn):
    if path.exists():
        return torch.load(path)
    result = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)
    return result


@torch.inference_mode()
def sp_clip_encode(win, x01: torch.Tensor, bs: int = 16) -> dict[str, torch.Tensor]:
    """Single-pass OpenCLIP global + patch-token encoding (no 365-window sweep)."""
    m = win.model
    m.eval()
    imgs, patches = [], []
    for i in range(0, len(x01), bs):
        batch = win.pre_processor(x01[i : i + bs])
        if m.apply_transform:
            batch = torch.stack([m.transform(im) for im in batch])
        ie, pe = m.clip.encode_image(batch)
        imgs.append(ie.half())
        patches.append(pe.half())
    return {"img": torch.cat(imgs), "patch": torch.cat(patches)}


class SinglePassClipScorer:
    """Zero-shot global CLIP prompt score (k=0) and WinCLIP+ patch-association score (k>=1)."""

    def __init__(self, win, test_emb: dict, patch_cube: torch.Tensor):
        m = win.model
        self.grid = tuple(m.grid_size)
        text = m.text_embeddings.float()
        self.zs_img = class_scores(test_emb["img"].float(), text, m.temperature, target_class=1)
        self.patch_cube = patch_cube

    def _upsample(self, m: torch.Tensor) -> torch.Tensor:
        return F.interpolate(m[:, None], size=(MAP_RES, MAP_RES), mode="bilinear", align_corners=False)[:, 0]

    def __call__(self, pos: list[int]):
        if not pos:
            return self.zs_img, None
        va = self.patch_cube[:, :, pos].amin(dim=2) / 2.0
        return (self.zs_img + va.amax(dim=1)) / 2.0, self._upsample(va.reshape(-1, *self.grid))


def evaluate_category(cat: str, pc, dino, args) -> tuple[list[dict], list[dict]]:
    t0 = time.perf_counter()
    print(f"\n=== Category: {cat} ===", flush=True)
    train, test, _, y, gt = load_datasets(args.data_root, category=cat)
    n_train = len(train[PC_RES])
    refsets = reference_sets(n_train=n_train, k_max=max(K_EVAL), n_seeds=N_SEEDS)
    union = sorted({i for v in refsets.values() for i in v})
    upos = {i: p for p, i in enumerate(union)}
    print(f"  Loaded {n_train} train / {len(y)} test images ({len(union)} distinct k<=16 refs)", flush=True)

    cat_cache = args.cache_dir / cat
    screw_cache = Path(".cache/foundation_fewshot")

    # Reuse existing screw cubes if available
    pc_cache_path = (
        screw_cache / "pc_cubes_clean.pt"
        if cat == "screw" and (screw_cache / "pc_cubes_clean.pt").exists()
        else cat_cache / "pc_cubes_clean.pt"
    )
    dino_cache_path = (
        screw_cache / "dino_cubes_clean448.pt"
        if cat == "screw" and (screw_cache / "dino_cubes_clean448.pt").exists()
        else cat_cache / "dino_cubes_clean448.pt"
    )

    train256, test256 = u8_to_float(train[PC_RES]), u8_to_float(test[PC_RES])
    train448, test448 = u8_to_float(train[DINO_RES]), u8_to_float(test[DINO_RES])

    pc_full, pc_rot = cached(pc_cache_path, lambda: pc_cubes(pc, test256, train256, union))
    print(f"  PatchCore cubes ready ({time.perf_counter() - t0:.0f}s)", flush=True)

    dino_full, dino_rot, dino_tmask = cached(
        dino_cache_path, lambda: dino_cubes(dino, test448, train448, union)
    )
    print(f"  AnomalyDINO cubes ready ({time.perf_counter() - t0:.0f}s)", flush=True)

    class_label = cat.replace("_", " ")
    win = WinClip(class_name=class_label, k_shot=0)
    win.model.setup(class_label, None)
    if cat == "screw" and (screw_cache / "winclip_train.pt").exists() and (screw_cache / "winclip_test_none0.pt").exists():
        sp_train = torch.load(screw_cache / "winclip_train.pt")
        sp_test = torch.load(screw_cache / "winclip_test_none0.pt")
    else:
        sp_train = cached(cat_cache / "sp_clip_train.pt", lambda: sp_clip_encode(win, train256))
        sp_test = cached(cat_cache / "sp_clip_test.pt", lambda: sp_clip_encode(win, test256))
    sp_cube = cos_cube(F.normalize(sp_test["patch"].float(), dim=-1), F.normalize(sp_train["patch"].float(), dim=-1))
    spsc = SinglePassClipScorer(win, sp_test, sp_cube)
    print(f"  Single-pass CLIP cubes ready ({time.perf_counter() - t0:.0f}s)", flush=True)

    ident = lambda idx: idx  # noqa: E731
    in_union = lambda idx: [upos[i] for i in idx]  # noqa: E731
    shots_full = K_EVAL + [n_train]

    configs = [
        (M_PC, lambda p: score_pc(pc_full, p), ident, shots_full),
        (M_PC_ROT, lambda p: score_pc(pc_rot, p), in_union, K_EVAL),
        (M_DINO, lambda p: score_dino(dino_full, p, dino_tmask), ident, shots_full),
        (M_DINO_ROT, lambda p: score_dino(dino_rot, p, dino_tmask), in_union, K_EVAL),
        (M_SP, spsc, ident, [0] + shots_full),
    ]

    run_rows, scores = [], {}
    for model_name, fn, pos_of, ks in configs:
        for k in ks:
            k_label = "full" if k == n_train else str(k)
            seeds = [0] if k in (0, n_train) else range(N_SEEDS)
            for s in seeds:
                idx = list(range(n_train)) if k == n_train else refsets[s][:k]
                img, maps = fn(pos_of(idx))
                img_np = img.numpy().astype(np.float64)
                run_rows.append(
                    {
                        "category": cat,
                        "model": model_name,
                        "k_shot": k,
                        "k_label": k_label,
                        "seed": s,
                        **image_metrics(y, img_np),
                        "pixel_auroc": float("nan") if maps is None else pixel_auroc(gt, maps),
                    }
                )
                scores[(model_name, k_label, s)] = img_np

    # Paired bootstrap comparisons for this category
    def runs_of(m, kl):
        return [v for (mm, kk, _), v in sorted(scores.items(), key=lambda kv: kv[0][2]) if mm == m and kk == kl]

    pairs = [
        (M_PC_ROT, "1", M_PC, "1", "rot8_effect_patchcore_k1"),
        (M_PC_ROT, "4", M_PC, "4", "rot8_effect_patchcore_k4"),
        (M_PC_ROT, "16", M_PC, "16", "rot8_effect_patchcore_k16"),
        (M_DINO_ROT, "1", M_DINO, "1", "rot8_effect_dino_k1"),
        (M_DINO_ROT, "4", M_DINO, "4", "rot8_effect_dino_k4"),
        (M_DINO_ROT, "16", M_DINO, "16", "rot8_effect_dino_k16"),
        (M_DINO, "1", M_PC, "1", "dino_vs_patchcore_unrotated_k1"),
        (M_DINO, "4", M_PC, "4", "dino_vs_patchcore_unrotated_k4"),
        (M_DINO_ROT, "1", M_PC, "1", "dino_rot8_vs_patchcore_k1"),
        (M_DINO, "16", M_PC, "full", "dino_k16_vs_patchcore_full"),
        (M_DINO_ROT, "16", M_PC, "full", "dino_rot8_k16_vs_patchcore_full"),
    ]
    paired_rows = []
    for ma, ka, mb, kb, tag in pairs:
        a, b = runs_of(ma, ka), runs_of(mb, kb)
        diff = boot_seed_mean_auc(y, a) - boot_seed_mean_auc(y, b)
        point = np.mean([roc_auc_score(y, s) for s in a]) - np.mean([roc_auc_score(y, s) for s in b])
        lo, hi = ci(diff)
        paired_rows.append(
            {
                "category": cat,
                "comparison": tag,
                "a": f"{ma} k={ka}",
                "b": f"{mb} k={kb}",
                "diff_auroc": round(float(point), 4),
                "ci_low": round(float(lo), 4),
                "ci_high": round(float(hi), 4),
                "ci_excludes_0": bool(lo > 0 or hi < 0),
            }
        )
    return run_rows, paired_rows, y, scores


def summarize_runs(runs: pd.DataFrame, scores_by_cat: dict, y_by_cat: dict) -> pd.DataFrame:
    out = []
    for (cat, model, k_label), g in runs.groupby(["category", "model", "k_label"], sort=False):
        y = y_by_cat[cat]
        s_list = [scores_by_cat[cat][(model, k_label, s)] for s in g.seed]
        lo, hi = ci(boot_seed_mean_auc(y, s_list))
        out.append(
            {
                "category": cat,
                "model": model,
                "k_shot": int(g.k_shot.iloc[0]),
                "k_label": k_label,
                "n_seeds": len(g),
                "img_auroc_mean": g.img_auroc.mean(),
                "img_auroc_std": g.img_auroc.std(ddof=1) if len(g) > 1 else 0.0,
                "img_auroc_ci_low": lo,
                "img_auroc_ci_high": hi,
                "fpr95_mean": g.fpr_at_95tpr.mean(),
                "pixel_auroc_mean": g.pixel_auroc.mean(),
            }
        )
    return pd.DataFrame(out).round(4)


def make_plot(summary: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(CATEGORIES), figsize=(16.5, 5.0), dpi=160, sharey=True)
    x_map = {"0": 0, "1": 1, "4": 2, "16": 3, "full": 4}
    x_labels = ["0", "1", "4", "16", "all"]

    for ax, cat in zip(axes, CATEGORIES):
        sub = summary[summary.category == cat]
        for m in MODELS:
            g = sub[sub.model == m].copy()
            if g.empty:
                continue
            g["x"] = [x_map[kl] for kl in g.k_label]
            g = g.sort_values("x")
            ls = "--" if ("rot8" in m or m == M_SP) else "-"
            ax.errorbar(
                g["x"],
                g["img_auroc_mean"],
                yerr=g["img_auroc_std"],
                marker="o",
                ms=5,
                ls=ls,
                lw=1.9,
                capsize=2.5,
                color=COLORS[m],
                label=m,
            )
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Normal reference images (k)")
        ax.set_title(CATEGORY_TITLES.get(cat, cat), fontweight="bold", fontsize=11)
        ax.set_ylim(0.40, 1.02)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Image AUROC (mean ± std over 10 draws)")
    axes[0].legend(fontsize=8.2, loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=Path("data/mvtec"))
    p.add_argument("--out-dir", type=Path, default=Path("results/multicategory"))
    p.add_argument("--cache-dir", type=Path, default=Path(".cache/multicategory"))
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        torch.set_num_threads(args.threads)
        pc = Patchcore(backbone="resnet18", layers=["layer2", "layer3"], pre_trained=True)
        dino = AnomalyDINO(
            encoder_name="vit_small_patch14_dinov2",
            num_neighbours=1,
            masking=True,
            pre_processor=AnomalyDINO.configure_pre_processor(image_size=(DINO_RES, DINO_RES)),
        )
        all_runs, all_paired = [], []
        scores_by_cat, y_by_cat = {}, {}
        for cat in CATEGORIES:
            r, pr, y, sc = evaluate_category(cat, pc, dino, args)
            all_runs += r
            all_paired += pr
            y_by_cat[cat] = y
            scores_by_cat[cat] = sc

        runs_df = pd.DataFrame(all_runs)
        paired_df = pd.DataFrame(all_paired)
        summary_df = summarize_runs(runs_df, scores_by_cat, y_by_cat)

        runs_df.to_csv(args.out_dir / "multicategory_runs.csv", index=False)
        summary_df.to_csv(args.out_dir / "multicategory_summary.csv", index=False)
        paired_df.to_csv(args.out_dir / "multicategory_paired.csv", index=False)
        print("\n=== Multi-Category Summary ===")
        print(summary_df.to_string(index=False))
        print("\n=== Multi-Category Paired Comparisons ===")
        print(paired_df.to_string(index=False))
    else:
        summary_df = pd.read_csv(args.out_dir / "multicategory_summary.csv")

    make_plot(summary_df, args.out_dir / "multicategory_summary.png")


if __name__ == "__main__":
    main()
