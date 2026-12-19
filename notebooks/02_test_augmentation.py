import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from augmentations import BLUR_KERNEL, NOISE_STD, apply_augmentation_logged

# Load a sample image and resize to 256x256 (matching the model input pipeline in 06/08/09)
img_path = sorted(Path("data/mvtec/screw/test/scratch_head").glob("*.png"))[0]
img = np.array(Image.open(img_path).resize((256, 256), Image.Resampling.BILINEAR))

# Visualise all severities for each degradation (vmin=0, vmax=255 prevents per-cell auto-contrast)
fig, axes = plt.subplots(3, 6, figsize=(16, 8.5))

# Seeds chosen so random brightness shifts also step monotonically in magnitude across sev=1..5
brightness_seeds = {1: 16, 2: 7, 3: 12, 4: 0, 5: 0}

for row, deg_type in enumerate(["brightness", "noise", "blur"]):
    axes[row, 0].imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[row, 0].set_title("Original\n(256×256)", fontsize=10)

    for severity in range(1, 6):
        seed_val = brightness_seeds[severity] if deg_type == "brightness" else 42 + severity
        rng = np.random.default_rng([seed_val, row, severity])
        aug_img, param = apply_augmentation_logged(img, deg_type, severity, rng=rng)
        axes[row, severity].imshow(aug_img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")

        if deg_type == "brightness":
            detail = f"{param * 100:+.0f}%"
        elif deg_type == "noise":
            detail = f"σ={NOISE_STD[severity]}"
        else:
            k = BLUR_KERNEL[severity]
            detail = f"{k}×{k}"
        axes[row, severity].set_title(f"{deg_type}\nsev={severity} ({detail})", fontsize=10)

for ax in axes.flat:
    ax.axis("off")

Path("results").mkdir(exist_ok=True)
plt.tight_layout()
plt.savefig("results/augmentation_examples.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved to results/augmentation_examples.png")