"""Shared dataset loading, feature extraction, and cached few-shot scorers for MVTec AD."""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF
from anomalib.models.image.winclip.utils import class_scores, harmonic_aggregation
from torchvision.transforms import InterpolationMode

from distance_cubes import cos_cube, l2_cube, rotation_cube
from onnx_patchcore import MVTecDataModule, field

K_SHOTS = [1, 2, 4, 8, 16]
FULL_SHOT = 320
N_SEEDS = 10
PC_RES, DINO_RES, MAP_RES = 256, 448, 128

M_PC = "PatchCore R18"
M_PC_ROT = "PatchCore R18 + rot8"
M_DINO = "AnomalyDINO-S"
M_DINO_ROT = "AnomalyDINO-S + rot8"
M_WIN = "WinCLIP"
M_SP = "Single-pass CLIP"
MODEL_ORDER = [M_PC, M_PC_ROT, M_DINO, M_DINO_ROT, M_WIN, M_SP]
COLORS = {
    M_PC: "#2980b9",
    M_PC_ROT: "#85c1e9",
    M_DINO: "#1e8449",
    M_DINO_ROT: "#82e0aa",
    M_WIN: "#6c3483",
    M_SP: "#c39bd3",
}


def to_u8(img: torch.Tensor, size: int) -> torch.Tensor:
    im = TF.resize(img, [size, size], interpolation=InterpolationMode.BILINEAR, antialias=True).clamp(0.0, 1.0)
    return (im * 255.0).round().to(torch.uint8)


def u8_to_float(x: torch.Tensor) -> torch.Tensor:
    return x.float() / 255.0


def load_datasets(data_root: Path, category: str = "screw"):
    """Return train/test uint8 tensors at 256 and 448 px, test records, labels, and 128x128 GT masks."""
    dm = MVTecDataModule(
        root=str(data_root), category=category, train_batch_size=16, eval_batch_size=16, num_workers=0
    )
    dm.setup()

    train_items = []
    for batch in dm.train_dataloader():
        for p, im in zip(field(batch, "image_path"), field(batch, "image")):
            train_items.append((str(p), {s: to_u8(im, s) for s in (PC_RES, DINO_RES)}))
    train_items.sort(key=lambda t: t[0])
    train = {s: [t[1][s] for t in train_items] for s in (PC_RES, DINO_RES)}

    test_items = []
    for batch in dm.test_dataloader():
        imgs, labels, paths = field(batch, "image"), field(batch, "gt_label"), field(batch, "image_path")
        gt = field(batch, "gt_mask")
        for i in range(len(paths)):
            m = torch.zeros(imgs[i].shape[-2:]) if gt is None else gt[i].float()
            mask = F.adaptive_max_pool2d(m[None, None], MAP_RES)[0, 0].bool()
            test_items.append(
                (str(paths[i]), int(labels[i].item()), {s: to_u8(imgs[i], s) for s in (PC_RES, DINO_RES)}, mask)
            )
    test_items.sort(key=lambda t: t[0])

    test = {s: [t[2][s] for t in test_items] for s in (PC_RES, DINO_RES)}
    masks = [t[3] for t in test_items]
    records = [
        {
            "image_idx": i,
            "image_path": p,
            "defect_type": Path(p).parent.name,
            "label": label,
            "clean_u8": ims[PC_RES].permute(1, 2, 0).numpy(),
        }
        for i, (p, label, ims, _) in enumerate(test_items)
    ]
    train = {s: torch.stack(v) for s, v in train.items()}
    test = {s: torch.stack(v) for s, v in test.items()}
    y = np.array([r["label"] for r in records], dtype=int)
    return train, test, records, y, torch.stack(masks)


def reference_sets(n_train: int = FULL_SHOT, k_max: int = max(K_SHOTS), n_seeds: int = N_SEEDS) -> dict[int, list[int]]:
    """Seed -> first `k_max` indices of that seed's permutation; the k-shot set is the first k."""
    return {s: np.random.default_rng(s + 100).permutation(n_train)[:k_max].tolist() for s in range(n_seeds)}


@torch.inference_mode()
def pc_features(pc, x01: torch.Tensor, bs: int = 32) -> torch.Tensor:
    """PatchCore layer2+layer3 embeddings, (N, P, D)."""
    m = pc.model
    m.eval()
    out = []
    for i in range(0, len(x01), bs):
        b = pc.pre_processor(x01[i : i + bs])
        feats = {layer: m.feature_pooler(f) for layer, f in m.feature_extractor(b).items()}
        out.append(m.generate_embedding(feats).permute(0, 2, 3, 1).flatten(1, 2))
    return torch.cat(out)


@torch.inference_mode()
def dino_features(dino, x01: torch.Tensor, bs: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-normalised DINOv2 patch tokens (N, P, D) and anomalib's PCA foreground masks (N, P)."""
    m = dino.model
    m.eval()
    feats, masks = [], []
    for i in range(0, len(x01), bs):
        b = dino.pre_processor(x01[i : i + bs])
        f = m.extract_features(b)
        grid = (b.shape[-2] // m.patch_size, b.shape[-1] // m.patch_size)
        mk = torch.from_numpy(m.compute_background_masks(f.cpu().numpy(), grid))
        mk[mk.sum(dim=1) < 0.05 * mk.shape[1]] = True  # mask collapsed: keep every patch
        feats.append(F.normalize(f, p=2, dim=-1))
        masks.append(mk)
    return torch.cat(feats), torch.cat(masks)


@torch.inference_mode()
def winclip_encode(win, x01: torch.Tensor, bs: int = 8, tag: str = "") -> dict[str, torch.Tensor]:
    """anomalib WinClipModel.encode_image: global, 2x2/3x3 window and patch embeddings (fp16)."""
    m = win.model
    m.eval()
    out = {"img": [], "w2": [], "w3": [], "patch": []}
    t0 = time.perf_counter()
    for i in range(0, len(x01), bs):
        ie, (w2, w3), pe = m.encode_image(win.pre_processor(x01[i : i + bs]))
        for key, v in zip(out, (ie, w2, w3, pe)):
            out[key].append(v.half())
        done = min(i + bs, len(x01))
        if done % 40 == 0 or done == len(x01):
            print(f"    [WinCLIP {tag}] {done}/{len(x01)} images, {time.perf_counter() - t0:.0f}s", flush=True)
    return {k: torch.cat(v) for k, v in out.items()}


def pc_cubes(pc, test_x01: torch.Tensor, ref_x01: torch.Tensor, rot_pos: list[int] | None):
    """PatchCore L2 cubes vs. all given references, plus rotation-augmented cube for `rot_pos`."""
    t = pc_features(pc, test_x01)
    base = l2_cube(t, pc_features(pc, ref_x01))
    rot = None
    if rot_pos is not None:
        rot = rotation_cube(base[:, :, rot_pos], ref_x01[rot_pos], lambda xr: l2_cube(t, pc_features(pc, xr)))
    return base, rot


def dino_cubes(dino, test_x01: torch.Tensor, ref_x01: torch.Tensor, rot_pos: list[int] | None):
    """AnomalyDINO cosine cubes vs. all given references, plus rotation-augmented cube for `rot_pos`."""
    t, t_mask = dino_features(dino, test_x01)
    r, r_mask = dino_features(dino, ref_x01)
    base = cos_cube(t, r, r_mask)
    del r
    rot = None
    if rot_pos is not None:
        rot = rotation_cube(base[:, :, rot_pos], ref_x01[rot_pos], lambda xr: cos_cube(t, *dino_features(dino, xr)))
    return base, rot, t_mask


def winclip_cubes(test_emb: dict, ref_emb: dict) -> dict[str, torch.Tensor]:
    """Cosine-distance cubes for the patch scale and both window scales."""
    return {
        key: cos_cube(F.normalize(test_emb[key].float(), dim=-1), F.normalize(ref_emb[key].float(), dim=-1))
        for key in ("patch", "w2", "w3")
    }


class WinClipScorer:
    """Reproduces WinClipModel.forward from cached encodings for any reference subset."""

    def __init__(self, win, test_emb: dict, cubes: dict | None):
        self.m = win.model
        self.cubes = cubes
        self.grid = tuple(self.m.grid_size)
        text = self.m.text_embeddings.float()
        self.zs_img = class_scores(test_emb["img"].float(), text, self.m.temperature, target_class=1)
        windows = [test_emb["w2"].float(), test_emb["w3"].float()]
        self.zs_map = self.m._compute_zero_shot_scores(self.zs_img, windows)  # noqa: SLF001

    def _upsample(self, m: torch.Tensor) -> torch.Tensor:
        return F.interpolate(m[:, None], size=(MAP_RES, MAP_RES), mode="bilinear", align_corners=False)[:, 0]

    def few_shot_map(self, pos: list[int]):
        va = {k: self.cubes[k][:, :, pos].amin(dim=2) / 2.0 for k in ("patch", "w2", "w3")}
        maps = [va["patch"].reshape(-1, *self.grid)]
        for key, mask in zip(("w2", "w3"), self.m.masks):
            maps.append(harmonic_aggregation(va[key], self.grid, mask))
        return torch.stack(maps).mean(dim=0), va["patch"]

    def winclip(self, pos: list[int]):
        if not pos:
            return self.zs_img, self._upsample(self.zs_map)
        fs, _ = self.few_shot_map(pos)
        return (self.zs_img + fs.amax(dim=(-2, -1))) / 2.0, self._upsample((self.zs_map + fs) / 2.0)

    def single_pass(self, pos: list[int]):
        va = self.cubes["patch"][:, :, pos].amin(dim=2) / 2.0
        return (self.zs_img + va.amax(dim=1)) / 2.0, self._upsample(va.reshape(-1, *self.grid))
