"""Precomputed patch-distance cubes and few-shot scorers for PatchCore and AnomalyDINO."""

import torch
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF
from torchvision.transforms import InterpolationMode

ROT_ANGLES = [45, 90, 135, 180, 225, 270, 315]  # in addition to the unrotated reference


def rotate_batch(x01: torch.Tensor, angle: float) -> torch.Tensor:
    """Rotate each [0, 1] CHW image about its centre, filling exposed corners with median border colour."""
    out = []
    for im in x01:
        border = torch.cat([im[:, 0, :], im[:, -1, :], im[:, :, 0], im[:, :, -1]], dim=1).median(dim=1).values
        out.append(TF.rotate(im, angle, interpolation=InterpolationMode.BILINEAR, fill=border.tolist()))
    return torch.stack(out)


@torch.inference_mode()
def cos_cube(
    test: torch.Tensor, refs: torch.Tensor, ref_masks: torch.Tensor | None = None, chunk: int = 32768
) -> torch.Tensor:
    """Cosine-distance cube (N_test, P, R) for L2-normalised patch embeddings."""
    n, p, d = test.shape
    flat = test.reshape(-1, d).float()
    out = torch.empty(n * p, len(refs))
    for r in range(len(refs)):
        ref = refs[r].float()
        if ref_masks is not None:
            ref = ref[ref_masks[r]]
        for c in range(0, len(flat), chunk):
            out[c : c + chunk, r] = 1.0 - (flat[c : c + chunk] @ ref.T).amax(dim=1)
    return out.view(n, p, -1).clamp_(0.0, 2.0)


@torch.inference_mode()
def l2_cube(test: torch.Tensor, refs: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    """Euclidean-distance cube (N_test, P, R) from each test patch to its nearest patch in reference r."""
    n, p, d = test.shape
    flat = test.reshape(-1, d)
    tn = (flat**2).sum(dim=1)
    out = torch.empty(n * p, len(refs))
    for r in range(len(refs)):
        ref = refs[r]
        rn = (ref**2).sum(dim=1)
        for c in range(0, len(flat), chunk):
            d2 = tn[c : c + chunk, None] + rn[None] - 2.0 * flat[c : c + chunk] @ ref.T
            out[c : c + chunk, r] = d2.amin(dim=1).clamp_min(0.0).sqrt()
    return out.view(n, p, -1)


def rotation_cube(
    base_cube: torch.Tensor, ref_x01: torch.Tensor, cube_fn, angles: list[int] = ROT_ANGLES
) -> torch.Tensor:
    """Element-wise min over the unrotated cube and cubes of each rotated copy of `ref_x01`."""
    out = base_cube.clone()
    for a in angles:
        torch.minimum(out, cube_fn(rotate_batch(ref_x01, a)), out=out)
    return out


def to_map(patch_scores: torch.Tensor, grid: int, blur: bool, map_res: int = 128) -> torch.Tensor:
    m = F.interpolate(patch_scores.view(-1, 1, grid, grid), size=(map_res, map_res), mode="bilinear", align_corners=False)
    if blur:  # anomalib's AnomalyMapGenerator uses sigma=4 at 256 px -> sigma=2 at 128 px
        m = TF.gaussian_blur(m, kernel_size=[9, 9], sigma=[2.0, 2.0])
    return m[:, 0]


def score_pc(cube: torch.Tensor, pos: list[int], map_res: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    patch = cube[:, :, pos].amin(dim=2)
    return patch.amax(dim=1), to_map(patch, int(patch.shape[1] ** 0.5), blur=True, map_res=map_res)


def score_dino(
    cube: torch.Tensor, pos: list[int], test_mask: torch.Tensor, map_res: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    patch = cube[:, :, pos].amin(dim=2) * test_mask
    top = max(1, int(patch.shape[1] * 0.01))
    return patch.topk(top, dim=1).values.mean(dim=1), to_map(patch, int(patch.shape[1] ** 0.5), blur=True, map_res=map_res)
