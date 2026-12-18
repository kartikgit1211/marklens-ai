"""Phase 8A: Triplet-margin contrastive training with strict brand-disjoint train/val/test split."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.embeddings.siamese import SIAMESE_INPUT_SIZE, SiameseLogoEncoder, load_siamese_encoder
from evaluation.eval_retrieval import compute_retrieval_metrics
from scripts.seed_trademarks import SAMPLE_BRANDS


@dataclass(frozen=True)
class ContrastiveTrainConfig:
    seed: int = 42
    epochs: int = 22
    batch_brands: int = 18
    views_per_brand: int = 4
    margin: float = 0.25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_synthetic_trainval_brands: int = 24
    val_brand_count: int = 6
    weights_out: str = "data/weights/siamese_triplet.pt"
    history_out: str = "data/artifacts/contrastive_training_history.json"
    curve_out: str = "docs/contrastive_loss_curve.png"
    config_out: str = "data/artifacts/contrastive_config.json"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _generate_synthetic_brand_logo(brand_idx: int, label: str, rng: random.Random) -> np.ndarray:
    """Create a synthetic training/validation emblem disjoint from SAMPLE_BRANDS."""
    bg_palette = [(18, 26, 51), (15, 23, 42), (28, 25, 48), (12, 30, 36)]
    fg_palette = [
        (34, 211, 238),
        (139, 92, 246),
        (236, 72, 153),
        (74, 222, 128),
        (250, 204, 21),
        (248, 113, 113),
        (56, 189, 248),
        (251, 146, 60),
    ]
    bg = bg_palette[brand_idx % len(bg_palette)]
    c1 = fg_palette[brand_idx % len(fg_palette)]
    c2 = fg_palette[(brand_idx + 3) % len(fg_palette)]

    im = Image.new("RGB", (192, 192), bg)
    draw = ImageDraw.Draw(im)
    motif = brand_idx % 6

    if motif == 0:
        draw.polygon([(96, 22), (32, 142), (160, 142)], fill=c1)
        draw.ellipse([74, 68, 118, 112], fill=c2)
    elif motif == 1:
        draw.rounded_rectangle([34, 30, 158, 134], radius=22, outline=c1, width=10)
        draw.rectangle([62, 58, 130, 106], fill=c2)
    elif motif == 2:
        draw.ellipse([34, 24, 158, 148], fill=c1)
        draw.polygon([(96, 40), (138, 86), (96, 132), (54, 86)], fill=c2)
    elif motif == 3:
        for bar_i in range(3):
            x0 = 42 + bar_i * 40
            y0 = 36 + (bar_i % 2) * 24
            draw.rectangle([x0, y0, x0 + 26, 136], fill=c1 if bar_i != 1 else c2)
    elif motif == 4:
        draw.polygon([(96, 24), (160, 62), (140, 138), (52, 138), (32, 62)], outline=c1, width=10)
        draw.ellipse([76, 64, 116, 104], fill=c2)
    else:
        draw.rectangle([78, 28, 114, 140], fill=c1)
        draw.rectangle([40, 66, 152, 102], fill=c2)

    jitter_y = 152 + rng.randint(-4, 4)
    draw.text((40, jitter_y), label[:10].upper(), fill=(235, 240, 250))
    return np.asarray(im, dtype=np.uint8)


def _augment_logo_view(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic geometric/photometric perturbations matching Phase 7 conditions."""
    out = rgb.copy()
    h, w = out.shape[:2]

    # 1. Rotation (-45 to +45 deg)
    if rng.random() < 0.85:
        angle = rng.uniform(-45.0, 45.0)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 2. Random central/jittered partial crop (55% to 92%)
    if rng.random() < 0.70:
        keep = rng.uniform(0.55, 0.92)
        nh, nw = max(32, int(h * keep)), max(32, int(w * keep))
        y0 = rng.randint(0, max(0, h - nh))
        x0 = rng.randint(0, max(0, w - nw))
        out = cv2.resize(out[y0 : y0 + nh, x0 : x0 + nw], (w, h), interpolation=cv2.INTER_AREA)

    # 3. Gaussian blur
    if rng.random() < 0.60:
        k = rng.choice([3, 5, 7])
        out = cv2.GaussianBlur(out, (k, k), 0)

    # 4. HSV colour shift
    if rng.random() < 0.65:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + rng.randint(-30, 30)) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + rng.randint(-35, 25), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    # 5. Mild JPEG compression
    if rng.random() < 0.50:
        ok, buf = cv2.imencode(
            ".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 88)]
        )
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return out


def _rgb_to_batch_tensor(images: list[np.ndarray]) -> torch.Tensor:
    tensors = []
    for im in images:
        res = cv2.resize(im, (SIAMESE_INPUT_SIZE, SIAMESE_INPUT_SIZE), interpolation=cv2.INTER_AREA)
        arr = (res.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensors.append(torch.from_numpy(arr.transpose(2, 0, 1)))
    return torch.stack(tensors, dim=0)


def build_brand_disjoint_splits(
    cfg: ContrastiveTrainConfig,
) -> tuple[list[tuple[int, str, np.ndarray]], list[tuple[int, str, np.ndarray]]]:
    """Build strictly brand-disjoint train and validation logo sets outside SAMPLE_BRANDS."""
    held_out_names = {b[0].lower() for b in SAMPLE_BRANDS}
    rng = random.Random(cfg.seed)

    brands: list[tuple[int, str, np.ndarray]] = []
    for idx in range(cfg.num_synthetic_trainval_brands):
        name = f"SynthTrainBrand{idx + 1:02d}"
        assert name.lower() not in held_out_names, "Leakage into held-out catalog!"
        img = _generate_synthetic_brand_logo(idx, name, rng)
        brands.append((idx + 1, name, img))

    rng.shuffle(brands)
    val_brands = brands[: cfg.val_brand_count]
    train_brands = brands[cfg.val_brand_count :]

    # Strict disjointness checks
    train_names = {b[1] for b in train_brands}
    val_names = {b[1] for b in val_brands}
    assert not (train_names & val_names)
    assert not ((train_names | val_names) & held_out_names)
    return train_brands, val_brands


def _batch_hard_triplet_loss(
    embeddings: torch.Tensor, labels: torch.Tensor, margin: float
) -> torch.Tensor:
    """Compute semi-hard/hard triplet margin loss across a mini-batch of normalized vectors."""
    dists = torch.cdist(embeddings, embeddings, p=2)
    n = labels.size(0)
    loss_fn = nn.TripletMarginLoss(margin=margin, p=2)
    losses = []

    for i in range(n):
        same_mask = (labels == labels[i]) & (torch.arange(n, device=labels.device) != i)
        diff_mask = labels != labels[i]
        if not torch.any(same_mask) or not torch.any(diff_mask):
            continue
        hardest_pos_idx = torch.argmax(dists[i].masked_fill(~same_mask, -1.0))
        hardest_neg_idx = torch.argmin(dists[i].masked_fill(~diff_mask, 1e6))
        losses.append(
            loss_fn(
                embeddings[i].unsqueeze(0),
                embeddings[hardest_pos_idx].unsqueeze(0),
                embeddings[hardest_neg_idx].unsqueeze(0),
            )
        )

    if not losses:
        return torch.tensor(0.0, requires_grad=True)
    return torch.stack(losses).mean()


def train_contrastive_encoder(cfg: ContrastiveTrainConfig | None = None) -> dict:
    """Train SiameseLogoEncoder with Triplet Margin Loss and save checkpoint & curves."""
    cfg = cfg or ContrastiveTrainConfig()
    _set_seed(cfg.seed)
    t0 = time.perf_counter()

    train_brands, val_brands = build_brand_disjoint_splits(cfg)
    rng = random.Random(cfg.seed + 101)

    model = SiameseLogoEncoder()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # Fixed brand-disjoint validation triplet tensor (deterministic across epochs)
    val_rng = random.Random(cfg.seed + 999)
    val_imgs, val_labels = [], []
    for bid, _name, img in val_brands:
        val_imgs.append(img)
        val_labels.append(bid)
        for _ in range(3):
            val_imgs.append(_augment_logo_view(img, val_rng))
            val_labels.append(bid)
    val_tensor = _rgb_to_batch_tensor(val_imgs)
    val_label_tensor = torch.tensor(val_labels, dtype=torch.long)

    best_val_loss = float("inf")
    best_epoch = 1
    history: list[dict] = []

    weights_path = Path(cfg.weights_out)
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        batch_imgs: list[np.ndarray] = []
        batch_labels: list[int] = []

        for bid, _name, anchor in train_brands[: cfg.batch_brands]:
            batch_imgs.append(anchor)
            batch_labels.append(bid)
            for _ in range(cfg.views_per_brand - 1):
                batch_imgs.append(_augment_logo_view(anchor, rng))
                batch_labels.append(bid)

        x_train = _rgb_to_batch_tensor(batch_imgs)
        y_train = torch.tensor(batch_labels, dtype=torch.long)

        optimizer.zero_grad()
        emb_train = model(x_train)
        train_loss = _batch_hard_triplet_loss(emb_train, y_train, margin=cfg.margin)
        train_loss.backward()
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            emb_val = model(val_tensor)
            val_loss = float(_batch_hard_triplet_loss(emb_val, val_label_tensor, margin=cfg.margin))

        rec = {
            "epoch": epoch,
            "train_loss": round(float(train_loss.item()), 4),
            "val_loss": round(val_loss, 4),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
        }
        history.append(rec)

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "config": asdict(cfg),
                },
                weights_path,
            )

    load_siamese_encoder.cache_clear()

    # Plot training/validation triplet loss curve cleanly
    curve_path = Path(cfg.curve_out)
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    epochs_axis = [h["epoch"] for h in history]
    ax.plot(epochs_axis, [h["train_loss"] for h in history], label="Train Triplet Loss", color="#22D3EE", linewidth=2)
    ax.plot(epochs_axis, [h["val_loss"] for h in history], label="Val Triplet Loss (Brand-Disjoint)", color="#EC4899", linewidth=2)
    ax.axvline(best_epoch, color="#FACC15", linestyle="--", linewidth=1.2, label=f"Best Checkpoint (Epoch {best_epoch})")
    ax.set_title("Phase 8A Siamese Triplet Training Curve (Synthetic Brand-Disjoint Split)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Triplet Margin Loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(curve_path, dpi=150)
    plt.close(fig)

    Path(cfg.config_out).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.config_out).write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    # Quick validation retrieval check on val_brands cleanly
    val_queries = [(b[1], _augment_logo_view(b[2], random.Random(cfg.seed + b[0]))) for b in val_brands]
    val_ret = compute_retrieval_metrics(
        val_brands,
        val_queries,
        use_pretrained=False,
        encoder_mode="fine_tuned",
        siamese_weights_path=weights_path,
    ) if "encoder_mode" in compute_retrieval_metrics.__code__.co_varnames else {}

    summary = {
        "trained_at": datetime.now(UTC).isoformat(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "train_brand_count": len(train_brands),
        "val_brand_count": len(val_brands),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "weights_path": str(weights_path),
        "curve_path": str(curve_path),
        "history": history,
        "val_retrieval_check": val_ret,
    }
    Path(cfg.history_out).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.history_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 8A Siamese Triplet logo encoder.")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cfg = ContrastiveTrainConfig(epochs=args.epochs, seed=args.seed)
    result = train_contrastive_encoder(cfg)
    print(
        json.dumps(
            {
                "best_epoch": result["best_epoch"],
                "best_val_loss": result["best_val_loss"],
                "wall_seconds": result["wall_seconds"],
                "weights_path": result["weights_path"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
