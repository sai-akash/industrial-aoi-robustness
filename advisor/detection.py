"""CPU adapters for the project's benchmark. Keep reference data request-local."""

import hashlib
import importlib
import threading
import time
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

WIN = "WinCLIP"
PC = "PatchCore"
DINO = "AnomalyDINO"
_LOCK = threading.Lock()
WIN_URL = "https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
WIN_HASH = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_inputs(method, query, refs):
    if method not in (WIN, PC, DINO):
        raise ValueError("Unknown detector")
    if method != WIN and not 1 <= len(refs) <= 16:
        raise ValueError("Supply 1–16 distinct good references from the same setup.")
    if method == WIN and refs:
        raise ValueError("WinCLIP runs without references.")
    ids = [digest(b) for b in refs]
    if len(set(ids)) != len(ids) or digest(query) in ids:
        raise ValueError(
            "Keep reference photos distinct from each other and the inspection photo."
        )
    return ids


def rgb(data, size):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image.")
    return cv2.cvtColor(
        cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )


@lru_cache(maxsize=3)
def _load(method):
    import torch

    bench = importlib.import_module("notebooks.09_foundation_models_fewshot")
    if method == PC:
        from torchvision.models import ResNet18_Weights

        pc = bench.Patchcore(
            backbone="resnet18", layers=["layer2", "layer3"], pre_trained=False
        )
        encoder = pc.model.feature_extractor.feature_extractor
        weights = ResNet18_Weights.DEFAULT.get_state_dict(
            progress=False, check_hash=True
        )
        encoder.load_state_dict(
            {k: weights[k] for k in encoder.state_dict() if k in weights}
        )
        return bench, pc.eval()
    if method == DINO:
        model = bench.AnomalyDINO(
            encoder_name="vit_small_patch14_dinov2",
            num_neighbours=1,
            masking=True,
            pre_processor=bench.AnomalyDINO.configure_pre_processor(
                image_size=(448, 448)
            ),
        )
        return bench, model.eval()
    if not bench.WINCLIP_PATCHED:
        raise RuntimeError("The benchmark window embedding fix must be enabled.")
    from anomalib.models.image.winclip import torch_model

    path = Path(torch.hub.get_dir()).parent / "aoi" / "winclip.pt"
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        torch.hub.download_url_to_file(
            WIN_URL, str(path), hash_prefix=WIN_HASH, progress=False
        )
    with path.open("rb") as file:
        if not hashlib.file_digest(file, "sha256").hexdigest().startswith(WIN_HASH):
            raise ValueError("Invalid WinCLIP checkpoint checksum")
    # Use OpenCLIP's official local checkpoint instead of its default HF mirror.
    with patch.object(torch_model, "PRETRAINED", str(path)):
        model = bench.WinClipModel(apply_transform=True).eval()
    return bench, model


def infer(method: str, query: bytes, refs: tuple[bytes, ...], part: str):
    ids = validate_inputs(method, query, refs)
    import torch

    with _LOCK, torch.inference_mode():
        bench, model = _load(method)
        size = {WIN: 240, PC: 256, DINO: 448}[method]
        images = np.stack([rgb(data, size) for data in (query, *refs)])
        if any(np.array_equal(images[0], x) for x in images[1:]):
            raise ValueError(
                "Inspection image matches a reference at model resolution."
            )
        batch = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
        start = time.perf_counter()
        if method == WIN:
            if model.class_name != part:
                model.setup(part, None)
            pred = model(batch)
            scores, maps = pred.pred_score, pred.anomaly_map
        elif method == PC:
            features = bench.pc_features(model, batch, bs=4)
            cube = bench.l2_cube(features[:1], features[1:])
            scores, maps = bench.score_pc(cube, list(range(len(refs))))
        else:
            features, masks = bench.dino_features(model, batch, bs=2)
            cube = bench.cos_cube(features[:1], features[1:], masks[1:])
            scores, maps = bench.score_dino(cube, list(range(len(refs))), masks[:1])
        elapsed = 1000 * (time.perf_counter() - start)
        heat = maps[0].cpu().numpy().copy()
        score = float(scores.item())
        if not np.isfinite(heat).all() or not np.isfinite(score):
            raise ValueError("Non-finite model output")
        return dict(
            model=method,
            score=score,
            reference_sha256=ids,
            part_prompt=part if method == WIN else None,
            input_px=size,
            model_ms=round(elapsed, 2),
            map_range=[float(heat.min()), float(heat.max())],
        ), heat


def overlay(gray, heat):
    """Relative scale for localization only. Constant responses get no highlight."""
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if np.ptp(heat) < 1e-6:
        return base
    strength = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    strength = cv2.resize(strength, (gray.shape[1], gray.shape[0]))
    color = cv2.cvtColor(
        cv2.applyColorMap(strength, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB
    )
    return cv2.addWeighted(base, 0.5, color, 0.5, 0)


def interpret(method, score, threshold=None):
    if threshold is None:
        if method != WIN:
            return "Uncalibrated · review heatmap"
        threshold = 0.5
    return "Anomaly indicated" if score >= threshold else "Below alert threshold"


def guidance(img, task, verdict):
    dark = float(100 * (img <= 5).mean())
    bright = float(100 * (img >= 250).mean())
    from advisor.options import lighting

    trial = lighting(task, bright > 1)[0]
    notes = []
    if bright > 1:
        notes.append("Reduce exposure and retest for glare.")
    if dark > 5:
        notes.append("Check shadows and add light before increasing exposure.")
    if verdict == "Anomaly indicated":
        notes.append(
            "Recapture with the light rotated. Verify whether the hotspot stays on the part."
        )
    else:
        notes.append("Check a known borderline defect under the same setup.")
    if task.motion == "conveyor":
        notes.append("Check exposure against the selected layout’s blur limit.")
    return dict(
        dark_pct=dark,
        saturated_pct=bright,
        laplacian_var=float(cv2.Laplacian(img, cv2.CV_64F).var()),
        light=trial["name"],
        advice=" ".join(notes) + " " + trial["test"],
    )
