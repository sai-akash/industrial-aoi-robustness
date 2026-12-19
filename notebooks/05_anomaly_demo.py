import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from augmentations import apply_augmentation
from anomalib.models import Patchcore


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
def run_inference(model: Patchcore, image: np.ndarray) -> tuple[float, np.ndarray]:
    """Run model inference on a single uint8 image, returning post-processed score and native-res anomaly map."""
    h, w = image.shape[:2]
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)

    img_tensor = torch.from_numpy(image).float().div(255.0).permute(2, 0, 1).unsqueeze(0)
    x = model.pre_processor(img_tensor) if getattr(model, "pre_processor", None) else img_tensor
    out = model.model(x)
    proc = model.post_processor(out) if getattr(model, "post_processor", None) else out

    pred_score = float(proc.pred_score.flatten()[0].item())
    amap = proc.anomaly_map.squeeze().cpu().numpy()
    if amap.shape != (h, w):
        amap = cv2.resize(amap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return pred_score, amap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--out", default="results/detection_demo_full.png")
    args = p.parse_args()

    model = load_patchcore(args.checkpoint)

    defect_types = ["scratch_head", "scratch_neck", "thread_side", "thread_top"]
    good_path = sorted(Path("data/mvtec/screw/test/good").glob("*.png"))[0]
    good_img = np.array(Image.open(good_path))

    fig, axes = plt.subplots(len(defect_types) + 1, 4, figsize=(14, 3.5 * (len(defect_types) + 1)))

    # Row 0: Good sample under different conditions
    conditions = [
        ("Clean", None, None),
        ("Brightness (sev=3)", "brightness", 3),
        ("Noise (sev=2)", "noise", 2),
        ("Blur (sev=3)", "blur", 3),
    ]

    for col, (cond_name, deg_type, severity) in enumerate(conditions):
        if deg_type is None:
            img = good_img.copy()
        else:
            rng = np.random.default_rng([42, col])
            img = apply_augmentation(good_img, deg_type, severity, rng=rng)

        score, _ = run_inference(model, img)
        axes[0, col].imshow(img, cmap="gray")
        axes[0, col].set_title(f"Good - {cond_name}\nScore: {score:.3f}", fontsize=10)
        axes[0, col].axis("off")

    # Rows 1+: Different defect types (clean only), paired strictly by specimen stem
    for row, defect_type in enumerate(defect_types, start=1):
        defect_path = sorted(Path(f"data/mvtec/screw/test/{defect_type}").glob("*.png"))[0]
        mask_path = Path(f"data/mvtec/screw/ground_truth/{defect_type}/{defect_path.stem}_mask.png")

        defect_img = np.array(Image.open(defect_path))
        gt_mask = np.array(Image.open(mask_path))

        score, amap = run_inference(model, defect_img)
        axes[row, 0].imshow(defect_img, cmap="gray")
        axes[row, 0].set_title(f"{defect_type}\nScore: {score:.3f}", fontsize=10)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(amap, cmap="hot")
        axes[row, 1].set_title("Anomaly Map", fontsize=10)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(gt_mask, cmap="gray")
        axes[row, 2].set_title("Ground Truth", fontsize=10)
        axes[row, 2].axis("off")

        axes[row, 3].imshow(defect_img, cmap="gray")
        axes[row, 3].imshow(amap, cmap="hot", alpha=0.5)
        axes[row, 3].set_title("Overlay", fontsize=10)
        axes[row, 3].axis("off")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.suptitle("Anomaly Detection Across Defect Types", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()