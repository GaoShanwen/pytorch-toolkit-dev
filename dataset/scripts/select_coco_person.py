#!/usr/bin/env python3
"""Copy COCO images containing a non-crowd person with bbox short side >20px."""
import argparse
import json
import math
from pathlib import Path
import random
import shutil

DATASET = Path(__file__).resolve().parents[1] / "det-datasets"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DATASET / "annotations/instances_val2017.json")
    parser.add_argument("--images", type=Path, default=DATASET / "val2017")
    parser.add_argument("--output", type=Path, default=DATASET / "choosed")
    parser.add_argument("--min-short-side", type=float, default=20, help="Strict lower bound on clipped bbox short side, pixels")
    parser.add_argument("--limit", type=int, default=0, help="0 selects all eligible images; e.g. 500 for a calibration subset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-crowd", action="store_true", help="Include crowd annotations (excluded by default)")
    args = parser.parse_args()
    if not math.isfinite(args.min_short_side) or args.min_short_side < 0 or args.limit < 0:
        parser.error("Minimum short side must be finite and nonnegative; limit must be nonnegative")
    data = json.loads(args.annotations.read_text())
    person_ids = {category["id"] for category in data["categories"] if category["name"] == "person"}
    if not person_ids:
        parser.error("No person category found")
    images = {image["id"]: image for image in data["images"]}
    selected = {}
    for ann in data["annotations"]:
        if ann["category_id"] not in person_ids or (ann.get("iscrowd", 0) and not args.include_crowd):
            continue
        image = images.get(ann["image_id"])
        if image is None:
            continue
        x, y, w, h = ann["bbox"]
        if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0:
            continue
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(image["width"], x + w), min(image["height"], y + h)
        if min(x2 - x1, y2 - y1) <= args.min_short_side:
            continue
        selected.setdefault(ann["image_id"], []).append({
            "annotation_id": ann["id"], "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_area_px": (x2 - x1) * (y2 - y1)})
    eligible = sorted(selected)
    ids = list(eligible)
    if args.limit and len(ids) > args.limit:
        ids = sorted(random.Random(args.seed).sample(ids, args.limit))
    # Validate every source before copying; do not silently select fewer images.
    for image_id in ids:
        filename = images[image_id]["file_name"]
        if Path(filename).name != filename:
            raise ValueError(f"Expected a plain COCO filename: {filename}")
        if not (args.images / filename).is_file():
            raise FileNotFoundError(args.images / filename)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for image_id in ids:
        image = images[image_id]
        source, destination = args.images / image["file_name"], args.output / image["file_name"]
        if source.resolve() == destination.resolve():
            raise ValueError("Source and output image directories must differ")
        if destination.exists():
            if not destination.is_file() or source.stat().st_size != destination.stat().st_size:
                raise FileExistsError(f"Conflicting output file: {destination}")
        else:
            shutil.copy2(source, destination)
        records.append({"image_id": image_id, "file_name": image["file_name"],
                        "width": image["width"], "height": image["height"], "persons": selected[image_id]})
    manifest = {"annotations": str(args.annotations.resolve()), "min_short_side_exclusive": args.min_short_side,
                "include_crowd": args.include_crowd, "eligible_images": len(eligible),
                "selected_images": len(records), "seed": args.seed, "images": records}
    (args.output / "selection.json").write_text(json.dumps(manifest, indent=2))
    print(f"Eligible: {len(eligible)} images; selected: {len(records)}; output: {args.output}")
    print("Existing unrelated files in output are retained; selection.json lists this run's selection.")


if __name__ == "__main__":
    main()
