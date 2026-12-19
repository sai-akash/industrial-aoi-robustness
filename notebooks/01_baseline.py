import json
from pathlib import Path

import torch
from anomalib.engine import Engine
from anomalib.models import Patchcore

try:
    from anomalib.data import MVTecAD as MVTecDataModule
except ImportError:
    from anomalib.data import MVTec as MVTecDataModule

Path("checkpoints").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# Setup data
datamodule = MVTecDataModule(
    root=Path("data/mvtec"),
    category="screw",
    train_batch_size=8,
    eval_batch_size=8,
    num_workers=0,
)

# Setup model
model = Patchcore(
    backbone="resnet18",
    layers=["layer2", "layer3"],
)

# Train and evaluate
engine = Engine(max_epochs=1)
engine.fit(model=model, datamodule=datamodule)
results = engine.test(model=model, datamodule=datamodule)
print(results)

ckpt_path = Path("checkpoints/patchcore_screw.pt")
torch.save(model.state_dict(), ckpt_path)
print(f"\nModel saved to {ckpt_path}")

# Save baseline results
baseline_results = {
    "image_AUROC": float(results[0]["image_AUROC"]),
    "image_F1Score": float(results[0]["image_F1Score"]),
    "pixel_AUROC": float(results[0].get("pixel_AUROC", float("nan"))),
    "pixel_F1Score": float(results[0].get("pixel_F1Score", float("nan"))),
    "degradation": "none",
    "severity": 0,
}

with open("results/baseline_results.json", "w") as f:
    json.dump(baseline_results, f, indent=2)

print("Baseline results saved!")
