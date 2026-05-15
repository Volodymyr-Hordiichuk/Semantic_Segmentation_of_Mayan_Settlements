from pathlib import Path
import argparse

from segmentation.config import read_config
from segmentation.data import (
    build_pairs,
    extract_location_from_image,
    split_pairs,
    split_pairs_stratified,
)


def split_summary(name, pairs, max_examples=8):
    locations = []
    mask_names = set()

    for image_path, mask_path in pairs:
        location, _ = extract_location_from_image(image_path.name)
        if location is not None:
            locations.append(location)
        mask_names.add(mask_path.name)

    unique_locations = sorted(set(locations), key=lambda x: int(x) if x.isdigit() else x)

    lines = []
    lines.append(f"[{name}]")
    lines.append(f"  images: {len(pairs)}")
    lines.append(f"  unique locations: {len(unique_locations)}")
    lines.append(f"  unique mask files: {len(mask_names)}")

    if unique_locations:
        shown_locs = unique_locations[:10]
        lines.append(f"  location examples: {shown_locs}{' ...' if len(unique_locations) > 10 else ''}")

    lines.append("  pair examples:")
    for image_path, mask_path in pairs[:max_examples]:
        lines.append(f"    - {image_path.name} -> {mask_path.name}")

    if len(pairs) > max_examples:
        lines.append(f"    ... ({len(pairs) - max_examples} more pairs)")

    return lines


def main():
    parser = argparse.ArgumentParser(description="Explain how train/val/test data splits are created.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config YAML")
    parser.add_argument(
        "--report",
        type=str,
        default="optional/data_pipeline_report.txt",
        help="Where to save text report",
    )
    args = parser.parse_args()

    cfg = read_config(args.config)

    images_dir = Path(cfg["paths"]["images_dir"])
    masks_dir = Path(cfg["paths"]["masks_dir"])
    suffix = cfg["mask"]["suffix"]

    train_ratio = cfg["data"]["split"]["train"]
    val_ratio = cfg["data"]["split"]["val"]
    test_ratio = cfg["data"]["split"]["test"]

    seed = cfg["project"]["seed"]
    stratify_cfg = cfg["data"].get("stratify", {})
    stratify_enabled = bool(stratify_cfg.get("enabled", False))
    stratify_bins = int(stratify_cfg.get("bins", 8))

    all_images = sorted([p for p in images_dir.iterdir() if p.is_file()])
    all_masks = sorted([p for p in masks_dir.iterdir() if p.is_file()])

    pairs, missing_masks = build_pairs(images_dir, masks_dir, suffix)

    if stratify_enabled:
        train_pairs, val_pairs, test_pairs = split_pairs_stratified(
            pairs=pairs,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            num_bins=stratify_bins,
        )
        split_mode = f"stratified (bins={stratify_bins})"
    else:
        train_pairs, val_pairs, test_pairs = split_pairs(
            pairs=pairs,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        split_mode = "standard random/location-aware"

    lines = []
    lines.append("=== DATA PIPELINE EXPLANATION ===")
    lines.append("")
    lines.append("1) WHERE FILES ARE READ FROM")
    lines.append(f"   images_dir = {images_dir}")
    lines.append(f"   masks_dir  = {masks_dir}")
    lines.append(f"   images found: {len(all_images)}")
    lines.append(f"   masks found:  {len(all_masks)}")
    lines.append("")

    lines.append("2) HOW PAIRS ARE BUILT")
    lines.append("   image pattern: site<location>_<time>.jpg (or .png)")
    lines.append("   mask pattern : site_<location>.png or site<location>.png")
    lines.append("   for each image, location is extracted from image filename")
    lines.append("   one location mask is reused for all timeframes in that location")
    lines.append(f"   total pairs: {len(pairs)}")
    lines.append(f"   images without mask: {len(missing_masks)}")
    if missing_masks:
        lines.append(f"   missing examples: {missing_masks[:10]}")
    lines.append("")

    lines.append("3) HOW TRAIN/VAL/TEST SPLIT IS DONE")
    lines.append(f"   ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    lines.append(f"   seed: {seed}")
    lines.append(f"   split mode: {split_mode}")
    lines.append(
        "   note: for site<location>_<time> data, split is location-based to avoid time-leakage"
    )
    lines.append("")

    lines.extend(split_summary("TRAIN", train_pairs))
    lines.append("")
    lines.extend(split_summary("VAL", val_pairs))
    lines.append("")
    lines.extend(split_summary("TEST", test_pairs))
    lines.append("")

    lines.append("4) WHERE FILES PHYSICALLY LIVE")
    lines.append("   default: original files remain in Data_next/X and Data_next/Y")
    lines.append(
        "   if train.save_split_data=true, train_deeplab.py copies split files to runs/<run_name>/data/{train,val,test}/"
    )
    lines.append("")

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print("")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
