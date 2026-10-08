"""Convert Teledyne FLIR ADAS v2 (COCO JSON) thermal annotations to YOLO
labels mapped onto SkyVision's ObjectClass ids.

    python tools/flir_to_yolo.py --coco images_thermal_train/coco.json \
        --images images_thermal_train/data --out datasets/flir_thermal/train

FLIR ADAS v2 has 15 categories; only those relevant to navigation are kept.
Use the 16-bit pre-AGC TIFFs where possible so training matches the onboard
radiometric normalisation (perception/thermal.py).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# FLIR category name -> SkyVision ObjectClass id (see core/types.py)
NAME_MAP = {
    "person": 0,
    "car": 1, "truck": 1, "bus": 1, "motor": 1, "motorcycle": 1, "other vehicle": 1,
    "bike": 1, "bicycle": 1, "train": 1,
    "dog": 2, "deer": 2,
    "light": 3, "sign": 3, "street sign": 3, "traffic light": 3, "fire hydrant": 5,
}


def convert(coco: dict, out_dir: Path, image_dir: Path | None = None, link_images: bool = True) -> dict:
    out_dir = Path(out_dir)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    cat_map = {}
    for c in coco["categories"]:
        name = c["name"].strip().lower()
        if name in NAME_MAP:
            cat_map[c["id"]] = NAME_MAP[name]
    images = {im["id"]: im for im in coco["images"]}
    per_image: dict[int, list[str]] = {i: [] for i in images}
    kept = dropped = 0
    for ann in coco["annotations"]:
        cls = cat_map.get(ann["category_id"])
        im = images.get(ann["image_id"])
        if cls is None or im is None:
            dropped += 1
            continue
        x, y, w, h = ann["bbox"]
        W, H = im["width"], im["height"]
        if w <= 1 or h <= 1:
            dropped += 1
            continue
        cx, cy = (x + w / 2) / W, (y + h / 2) / H
        per_image[im["id"]].append(f"{cls} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")
        kept += 1
    for iid, lines in per_image.items():
        stem = Path(images[iid]["file_name"]).stem
        (out_dir / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        if image_dir is not None and link_images:
            src = Path(image_dir) / Path(images[iid]["file_name"]).name
            dst = out_dir / "images" / src.name
            if src.exists() and not dst.exists():
                os.symlink(src.resolve(), dst)
    return {"images": len(images), "boxes_kept": kept, "boxes_dropped": dropped}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--coco", required=True)
    p.add_argument("--images")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    coco = json.loads(Path(a.coco).read_text())
    print(json.dumps(convert(coco, Path(a.out), Path(a.images) if a.images else None)))


if __name__ == "__main__":
    main()
