"""PatchCore 3-stage decomposition (backbone, kNN, anomaly map) and ONNX Runtime utilities."""

import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

try:  # anomalib >= 2.0 name
    from anomalib.data import MVTecAD as MVTecDataModule
except ImportError:  # older alias
    from anomalib.data import MVTec as MVTecDataModule

__all__ = [
    "MVTecDataModule",
    "EmbeddingNet",
    "export_onnx",
    "field",
    "knn_stage",
    "make_session",
    "map_stage",
    "set_seed",
    "summarize",
    "time_calls",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def field(batch, name: str):
    """Read an attribute or dict key from an anomalib 1.x / 2.x batch."""
    return getattr(batch, name) if hasattr(batch, name) else batch[name]


def summarize(times_ms: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_p50_ms": round(float(np.percentile(times_ms, 50)), 2),
        f"{prefix}_p95_ms": round(float(np.percentile(times_ms, 95)), 2),
    }


def time_calls(fn, inputs, warmup: int, runs: int) -> np.ndarray:
    """Batch-1 latency in ms: call fn on inputs[k % len(inputs)] after warm-up."""
    for k in range(warmup):
        fn(inputs[k % len(inputs)])
    out = []
    for k in range(runs):
        x = inputs[k % len(inputs)]
        t0 = time.perf_counter()
        fn(x)
        out.append((time.perf_counter() - t0) * 1e3)
    return np.asarray(out)


class EmbeddingNet(torch.nn.Module):
    """Stage 1: CNN feature extraction -> pooled multi-layer patch embedding (B, D, H, W)."""

    def __init__(self, patchcore_model: torch.nn.Module):
        super().__init__()
        self.pm = patchcore_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.pm.feature_extractor(x)
        features = {layer: self.pm.feature_pooler(f) for layer, f in features.items()}
        return self.pm.generate_embedding(features)


@torch.inference_mode()
def knn_stage(pm, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 2: nearest-neighbor distance search -> (image score, patch-score grid)."""
    embedding = embedding.type(pm.memory_bank.dtype)
    batch_size, _, width, height = embedding.shape
    embedding = pm.reshape_embedding(embedding)
    patch_scores, locations = pm.nearest_neighbors(embedding=embedding, n_neighbors=1)
    patch_scores = patch_scores.reshape((batch_size, -1))
    locations = locations.reshape((batch_size, -1))
    pred_score = pm.compute_anomaly_score(patch_scores, locations, embedding)
    return pred_score, patch_scores.reshape((batch_size, 1, width, height))


@torch.inference_mode()
def map_stage(pm, patch_grid: torch.Tensor, output_size) -> torch.Tensor:
    """Stage 3: upsampled, Gaussian-smoothed anomaly heatmap at `output_size`."""
    return pm.anomaly_map_generator(patch_grid, output_size)


def export_onnx(net: torch.nn.Module, example: torch.Tensor, path: Path) -> None:
    kwargs = dict(
        input_names=["image"],
        output_names=["embedding"],
        dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
    )
    with torch.no_grad():
        try:  # PyTorch >= 2.5: use TorchScript exporter explicitly
            torch.onnx.export(net, example, str(path), dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(net, example, str(path), **kwargs)


def make_session(path: Path, threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
