import cv2
import numpy as np
from pydantic import NonNegativeInt, PositiveInt

from .optics import Pair, Schema


class ROI(Schema):
    x: NonNegativeInt
    y: NonNegativeInt
    width: PositiveInt
    height: PositiveInt

    def crop(self, img: np.ndarray) -> np.ndarray:
        if self.x + self.width > img.shape[1] or self.y + self.height > img.shape[0]:
            raise ValueError("ROI outside image")
        return img[self.y : self.y + self.height, self.x : self.x + self.width]


def measure(
    img: np.ndarray,
    defect: ROI | None,
    background: ROI,
    flat: ROI,
    reference: Pair | None = None,
) -> dict:
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError("Expected 8-bit grey image")
    b, n = [r.crop(img).astype(float) for r in (background, flat)]
    if n.size < 2:
        raise ValueError("Need at least two noise samples")
    sigma = float(n.std(ddof=1))
    result = dict(
        dark_pct=float(100 * (img <= 5).mean()),
        saturated_pct=float(100 * (img >= 250).mean()),
        histogram=np.bincount(img.ravel(), minlength=256).tolist(),
        laplacian_var=float(cv2.Laplacian(img, cv2.CV_64F).var()),
        edge_pct=float(100 * (cv2.Canny(img, 50, 150) > 0).mean()),
        noise_dn=sigma,
        background_dn=float(b.mean()),
    )
    if defect is not None:
        if np.shares_memory(defect.crop(img), background.crop(img)):
            raise ValueError("Separate defect and background")
        d = defect.crop(img)
        delta = float(d.mean() - b.mean())
        result.update(
            defect_dn=float(d.mean()),
            contrast_dn=abs(delta),
            weber=delta / b.mean() if b.mean() else None,
            cnr=abs(delta) / sigma if sigma else None,
        )
    if reference:
        mm, px = reference
        if min(mm, px) <= 0 or not np.isfinite(reference).all():
            raise ValueError("Invalid reference")
        result["mm_px"] = mm / px
    return result
