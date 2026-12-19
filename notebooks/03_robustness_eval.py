import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from augmentations import apply_augmentation
from anomalib.models import Patchcore

try:
    from anomalib.data import MVTecAD as MVTecDataModule
except ImportError:
    from anomalib.data import MVTec as MVTecDataModule


def field(batch, name):
    return getattr(batch, name) if hasattr(batch, name) else batch[name]


def load_patchcore(ckpt_arg: str | None = None) -> Patchcore:
    candidates = [Path(ckpt_arg)] if ckpt_arg else [
        Path("checkpoints/patchcore_screw.pt"),
        Path("checkpoints/patchscore_screw.pt"),
        Path("results/stats/engine/Patchcore/MVTecAD/screw/v0/weights/lightning/model.ckpt"),
    ]
    ckpt = next((p for p in candidates if p.exists()), None)
    if ckpt is None:
        raise FileNotFoundError("No PatchCore checkpoint found. Run notebooks/01_baseline.py or notebooks/08_robustness_stats.py first.")
    if ckpt.suffix == ".ckpt":
        return Patchcore.load_from_checkpoint(str(ckpt), weights_only=False).cpu().eval()
    model = Patchcore(backbone="resnet18", layers=["layer2", "layer3"])
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    if "model.memory_bank" in sd:
        model.model.memory_bank = torch.empty_like(sd["model.memory_bank"])
    model.load_state_dict(sd)
    return model.cpu().eval()


@torch.inference_mode()
def score_images(model: Patchcore, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    x = model.pre_processor(images) if getattr(model, "pre_processor", None) else images
    out = model.model(x)
    raw = out.pred_score.flatten().cpu().numpy()
    post_out = model.post_processor(out) if getattr(model, "post_processor", None) else out
    post = post_out.pred_score.flatten().cpu().numpy()
    return raw, post


def evaluate_with_augmentation(model, dataloader, degradation_type=None, severity=None, seed: int = 0, cond_idx: int = 0):
    """Evaluate model on native-resolution test set, optionally with augmentation applied."""
    all_labels, all_raw, all_post = [], [], []
    model.eval()
    img_idx = 0

    with torch.inference_mode():
        for batch in dataloader:
            images = field(batch, "image")
            labels = field(batch, "gt_label")

            if degradation_type is not None and severity is not None:
                augmented_images = []
                for img in images:
                    img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                    rng = np.random.default_rng([seed, cond_idx, img_idx])
                    aug_img = apply_augmentation(img_np, degradation_type, severity, rng=rng)
                    aug_t = torch.from_numpy(aug_img).float().div(255.0).permute(2, 0, 1)
                    augmented_images.append(aug_t)
                    img_idx += 1
                images = torch.stack(augmented_images)

            s_raw, s_post = score_images(model, images)
            all_labels.extend(labels.int().cpu().numpy())
            all_raw.extend(s_raw)
            all_post.extend(s_post)

    return float(roc_auc_score(all_labels, all_raw)), float(roc_auc_score(all_labels, all_post))


def main():
    p = argparse.ArgumentParser(description="Native-resolution (1024x1024) optical robustness evaluation.")
    p.add_argument("--data-root", default="data/mvtec")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/robustness_results_native1024.csv")
    args = p.parse_args()

    datamodule = MVTecDataModule(
        root=Path(args.data_root),
        category="screw",
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )
    datamodule.setup()
    model = load_patchcore(args.checkpoint)
    print("Model loaded!")

    test_dataloader = datamodule.test_dataloader()
    print("\nStarting native-resolution robustness evaluation...")
    print("=" * 50)

    results = []
    raw_auc, post_auc = evaluate_with_augmentation(model, test_dataloader)
    results.append({"degradation": "none", "severity": 0, "auroc": round(raw_auc, 4), "auroc_postprocessed": round(post_auc, 4)})
    print(f"Baseline AUROC: raw={raw_auc:.4f}, post={post_auc:.4f}")

    cond_idx = 1
    for deg_type in ["brightness", "noise", "blur"]:
        print(f"\nEvaluating {deg_type}...")
        for severity in [1, 2, 3, 4, 5]:
            raw_auc, post_auc = evaluate_with_augmentation(
                model, test_dataloader, deg_type, severity, seed=args.seed, cond_idx=cond_idx
            )
            cond_idx += 1
            results.append({
                "degradation": deg_type,
                "severity": severity,
                "auroc": round(raw_auc, 4),
                "auroc_postprocessed": round(post_auc, 4),
            })
            print(f"  Severity {severity}: raw AUROC = {raw_auc:.4f} (post = {post_auc:.4f})")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")

    print("\n" + "=" * 50)
    print("INFERENCE TIMING BENCHMARK")
    print("=" * 50)

    with torch.inference_mode():
        for batch in test_dataloader:
            _ = score_images(model, field(batch, "image"))
            break

    times, n_imgs = [], 0
    with torch.inference_mode():
        for batch in test_dataloader:
            xb = field(batch, "image")
            start = time.perf_counter()
            _ = score_images(model, xb)
            times.append(time.perf_counter() - start)
            n_imgs += len(xb)

    total_time = float(np.sum(times))
    avg_image_time = total_time / max(n_imgs, 1)
    print(f"Average per-image time (batch=8): {avg_image_time * 1000:.1f} ms")
    print(f"Throughput: {1.0 / avg_image_time:.1f} images/sec")
    print(f"Suitable for real-time (>30 fps): {'Yes' if avg_image_time < 1.0 / 30 else 'No'}")


if __name__ == "__main__":
    main()