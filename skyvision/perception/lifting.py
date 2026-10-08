"""2D detections -> 3D boxes using fused depth, plus detection merging.

Monocular 3D detectors trained on driving data transfer poorly to aerial
viewpoints, so 3D boxes are built by lifting 2D boxes with metric depth:
shrink the box, take the dominant depth cluster, unproject, fit a box.
"""
from __future__ import annotations

import numpy as np

from ..calibration.camera import Extrinsics, PinholeCamera
from ..core.types import (Detection2D, Detection3D, ObjectClass, VULNERABLE_CLASSES)

# Prior physical sizes (w, l, h) used when the depth cluster is too sparse
SIZE_PRIORS = {
    ObjectClass.PERSON: np.array([0.6, 0.6, 1.75]),
    ObjectClass.VEHICLE: np.array([1.9, 4.5, 1.6]),
    ObjectClass.ANIMAL: np.array([0.5, 1.2, 0.9]),
    ObjectClass.POLE: np.array([0.3, 0.3, 8.0]),
    ObjectClass.WIRE: np.array([0.05, 10.0, 0.05]),
    ObjectClass.STATIC_OBSTACLE: np.array([1.0, 1.0, 1.0]),
    ObjectClass.UNKNOWN: np.array([1.0, 1.0, 1.0]),
}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def merge_detections(fused: list[Detection2D], thermal: list[Detection2D],
                     iou_thresh: float = 0.4) -> list[Detection2D]:
    """Union of the fused head and the independent thermal-only detector.

    The thermal channel is a redundancy channel for vulnerable classes: its
    person/animal detections are added unless already covered by a fused
    detection, and they are never suppressed by the fused head. Thermal
    detections of other classes are ignored (fused head owns those).
    """
    out = list(fused)
    for t in thermal:
        if t.cls not in VULNERABLE_CLASSES:
            continue
        match = [f for f in fused if f.cls == t.cls and iou(f.box, t.box) >= iou_thresh]
        if match:
            # keep the fused box but take the higher confidence
            best = max(match, key=lambda f: iou(f.box, t.box))
            best.score = max(best.score, t.score)
        else:
            out.append(Detection2D(t.box.copy(), t.cls, t.score, source="thermal"))
    return out


def lift_detection(det: Detection2D, depth: np.ndarray, cam: PinholeCamera,
                   T_world_cam: Extrinsics, stamp: float, shrink: float = 0.25,
                   min_pixels: int = 12, bin_width: float = 0.5) -> Detection3D | None:
    """Lift one 2D box to a world-frame 3D box. Returns None without depth."""
    x1, y1, x2, y2 = det.box
    w, h = x2 - x1, y2 - y1
    sx, sy = shrink * w / 2, shrink * h / 2
    u0, u1 = int(max(0, x1 + sx)), int(min(cam.width, x2 - sx))
    v0, v1 = int(max(0, y1 + sy)), int(min(cam.height, y2 - sy))
    if u1 <= u0 or v1 <= v0:
        return None
    patch = depth[v0:v1, u0:u1]
    vals = patch[np.isfinite(patch) & (patch > 0)]
    if vals.size < min_pixels:
        return None
    # dominant depth mode = the object (background usually lies behind it)
    bins = np.arange(vals.min(), vals.max() + bin_width, bin_width)
    if len(bins) < 2:
        z = float(np.median(vals))
    else:
        hist, edges = np.histogram(vals, bins=bins)
        k = int(np.argmax(hist))
        sel = vals[(vals >= edges[k] - bin_width) & (vals <= edges[k + 1] + bin_width)]
        z = float(np.median(sel))
    uc, vc = (x1 + x2) / 2, (y1 + y2) / 2
    center_cam = np.array([(uc - cam.cx) / cam.fx * z, (vc - cam.cy) / cam.fy * z, z])
    # metric extent from the box size at that depth, floored by class prior
    ext = np.array([w / cam.fx * z, w / cam.fx * z, h / cam.fy * z])
    prior = SIZE_PRIORS.get(det.cls, SIZE_PRIORS[ObjectClass.UNKNOWN])
    size = np.where(ext > 0.05, ext, prior)
    center_world = T_world_cam.apply(center_cam[None])[0]
    return Detection3D(center_world, size, det.cls, det.score, stamp, det.source)


def lift_all(dets: list[Detection2D], depth: np.ndarray, cam: PinholeCamera,
             T_world_cam: Extrinsics, stamp: float) -> list[Detection3D]:
    out = []
    for d in dets:
        r = lift_detection(d, depth, cam, T_world_cam, stamp)
        if r is not None:
            out.append(r)
    return out
