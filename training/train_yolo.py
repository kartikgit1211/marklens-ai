"""Reproducible YOLOv8 single-class ('logo') fine-tuning script with brand-disjoint split."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit


def create_brand_disjoint_split(
    manifest_csv: Path,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, int]:
    """
    Split dataset strictly by brand_name and perceptual-hash cluster to prevent train/test leakage.

    Expected CSV columns: image_path, label_path, brand_name
    """
    df = pd.read_csv(manifest_csv)
    if df.empty:
        raise ValueError("Dataset manifest is empty.")

    # Group near-duplicates via pHash and assign unified group key combining brand + phash cluster
    seen_hashes: list[tuple[imagehash.ImageHash, str]] = []
    groups: list[str] = []
    for row in df.itertuples(index=False):
        with Image.open(row.image_path) as img:
            ph = imagehash.phash(img.convert("RGB"))
        matched_group = None
        for prev_ph, grp in seen_hashes:
            if (ph - prev_ph) <= 4:
                matched_group = grp
                break
        grp_id = matched_group or str(row.brand_name)
        seen_hashes.append((ph, grp_id))
        groups.append(grp_id)

    df["split_group"] = groups
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, groups=df["split_group"]))
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(gss2.split(temp_df, groups=temp_df["split_group"]))
    val_df = temp_df.iloc[val_rel].copy()
    test_df = temp_df.iloc[test_rel].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        img_out = out_dir / "images" / name
        lbl_out = out_dir / "labels" / name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for row in part.itertuples(index=False):
            src_img = Path(row.image_path)
            src_lbl = Path(row.label_path)
            if src_img.exists() and src_lbl.exists():
                shutil.copy2(src_img, img_out / src_img.name)
                shutil.copy2(src_lbl, lbl_out / src_lbl.name)
        part.to_csv(out_dir / f"{name}_manifest.csv", index=False)

    yaml_text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: logo\n"
    )
    (out_dir / "logo_dataset.yaml").write_text(yaml_text, encoding="utf-8")
    return {"train": len(train_df), "val": len(val_df), "test": len(test_df)}


def train_yolov8_logo_detector(
    data_yaml: Path,
    base_weights: str = "yolov8n.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 16,
    seed: int = 42,
    project_dir: Path = Path("runs/detect"),
) -> Path:
    """Fine-tune YOLOv8 with 1 class ('logo') using reproducible seed."""
    from ultralytics import YOLO

    model = YOLO(base_weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        single_cls=True,
        project=str(project_dir),
        name="marklens_logo_v1",
        exist_ok=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    dest = Path("data/weights/yolov8_logo.pt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare brand-split YOLO data & train 1-class logo detector.")
    parser.add_argument("--manifest", type=Path, default=None, help="CSV with image_path,label_path,brand_name")
    parser.add_argument("--split-dir", type=Path, default=Path("data/yolo_logo"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.manifest is None or not args.manifest.exists():
        print(
            "No dataset manifest supplied. Verify dataset licence in docs/DATASETS.md first, "
            "create manifest CSV, and re-run on GPU (e.g. Colab/Kaggle)."
        )
        return

    counts = create_brand_disjoint_split(args.manifest, args.split_dir, seed=args.seed)
    print("Brand-disjoint split counts:", counts)
    saved = train_yolov8_logo_detector(
        args.split_dir / "logo_dataset.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        seed=args.seed,
    )
    print("Saved best logo detector weights to:", saved)


if __name__ == "__main__":
    main()
