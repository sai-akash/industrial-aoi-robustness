"""Batch-first fix for anomalib's WinCLIP multi-scale window embeddings with OpenCLIP 3.x."""

import torch
from anomalib.models.image.winclip.torch_model import WinClipModel


def window_embeddings_batch_first(self, feature_map: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Compute per-window CLIP embeddings keeping OpenCLIP 3.x's batch-first (N, L, D) layout.

    anomalib permutes the masked windows to (L, N, D) before calling the open_clip transformer,
    but open_clip 3.x transformers take (N, L, D) and transpose internally when needed. With the
    extra permute, attention runs across windows instead of across tokens within one window, and
    every window collapses to the same embedding.
    """
    batch_size, n_masks = feature_map.shape[0], masks.shape[1]
    class_index = torch.zeros(1, n_masks, dtype=int, device=feature_map.device)
    masks = torch.cat((class_index, masks + 1)).T  # +1 accounts for the prepended class token
    masked = torch.cat([torch.index_select(feature_map, 1, mask) for mask in masks])
    visual = self.clip.visual
    masked = visual.transformer(visual.ln_pre(visual.patch_dropout(masked)))
    pooled, _ = visual._pool(masked)  # noqa: SLF001
    if visual.proj is not None:
        pooled = pooled @ visual.proj
    return pooled.reshape((n_masks, batch_size, -1)).permute(1, 0, 2)


def window_spread(embeddings: torch.Tensor) -> float:
    """Largest per-dimension std across the windows of one image; ~0 means all windows collapsed."""
    return embeddings[0].std(dim=0).max().item()


def apply_winclip_patch() -> None:
    """Monkey-patch anomalib's WinClipModel._get_window_embeddings in place."""
    WinClipModel._get_window_embeddings = window_embeddings_batch_first  # noqa: SLF001
