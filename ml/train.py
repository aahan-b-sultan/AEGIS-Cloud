"""Train and evaluate compact range-Doppler classifiers.

Examples:
    python -m ml.train --sequence 1
    python -m ml.train --sequence 3
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.radar_data import (  # noqa: E402
    CLASSES,
    Recording,
    discover_recordings,
    make_split,
    save_split,
    split_leakage,
)
from ml.data import load_dataset  # noqa: E402
from ml.model import build_model  # noqa: E402
from ml.torch_data import (  # noqa: E402
    DEFAULT_ABS_MAX,
    DEFAULT_ABS_MIN,
    RadarWindowDataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data_lake"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "artifacts" / "cache"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "artifacts" / "splits" / "recording_split.json"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "ai_models"
DEFAULT_EVAL_DIR = PROJECT_ROOT / "artifacts" / "eval"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def ensure_split(
    recordings: dict[str, Recording],
    path: Path,
    *,
    rebuild: bool,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict:
    if path.exists() and not rebuild:
        split = json.loads(path.read_text(encoding="utf-8"))
    else:
        split = make_split(
            recordings,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )
        save_split(split, path)

    all_keys = set(split["train"]) | set(split["val"]) | set(split["test"])
    missing = sorted(all_keys - set(recordings))
    if missing:
        raise RuntimeError(f"Split references {len(missing)} missing recordings: {missing[:5]}")
    leakage = split_leakage(split)
    if any(leakage["recording_overlap"].values()) or any(
        leakage["session_group_overlap"].values()
    ):
        raise RuntimeError(f"Split leakage detected: {leakage}")
    return split


def class_weights(dataset: RadarWindowDataset, max_weight: float = 20.0) -> torch.Tensor:
    labels = [dataset.loaded[key].label for key, _ in dataset.samples]
    counts = np.bincount(labels, minlength=len(CLASSES)).astype(np.float64)
    weights = counts.sum() / (len(CLASSES) * np.maximum(counts, 1.0))
    return torch.tensor(np.minimum(weights, max_weight), dtype=torch.float32)


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, use_amp):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch = y.numel()
        total_loss += float(loss.detach()) * batch
        total_correct += int((logits.detach().argmax(1) == y).sum())
        total += batch
    return total_loss / max(total, 1), total_correct / max(total, 1)


@torch.inference_mode()
def collect_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    total_loss = 0.0
    total = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        total_loss += float(criterion(logits, y))
        total += y.numel()
        logits_list.append(logits.float().cpu().numpy())
        labels_list.append(y.cpu().numpy())
    return (
        np.concatenate(logits_list, axis=0),
        np.concatenate(labels_list, axis=0),
        total_loss / max(total, 1),
    )


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    best_temperature = 1.0
    best_nll = float("inf")
    for temperature in np.linspace(0.5, 5.0, 181):
        probs = softmax(logits, float(temperature))
        nll = -float(np.mean(np.log(probs[np.arange(len(labels)), labels] + 1e-12)))
        if nll < best_nll:
            best_nll = nll
            best_temperature = float(temperature)
    return best_temperature


def metrics_from_probs(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    temperature: float,
    threshold: float,
) -> dict:
    preds = probs.argmax(axis=1)
    max_prob = probs.max(axis=1)
    entropy = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    accepted = max_prob >= threshold
    accepted_correct = (preds[accepted] == labels[accepted]) if accepted.any() else np.array([])
    return {
        "accuracy": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "weighted_f1": float(f1_score(labels, preds, average="weighted")),
        "per_class": {
            CLASSES[i]: {
                "precision": float(
                    classification_report(
                        labels,
                        preds,
                        labels=[i],
                        output_dict=True,
                        zero_division=0,
                    )[str(i)]["precision"]
                ),
                "recall": float(
                    classification_report(
                        labels,
                        preds,
                        labels=[i],
                        output_dict=True,
                        zero_division=0,
                    )[str(i)]["recall"]
                ),
                "f1": float(
                    classification_report(
                        labels,
                        preds,
                        labels=[i],
                        output_dict=True,
                        zero_division=0,
                    )[str(i)]["f1-score"]
                ),
                "support": int((labels == i).sum()),
            }
            for i in range(len(CLASSES))
        },
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
        "temperature": float(temperature),
        "uncertainty_threshold": float(threshold),
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float(accepted_correct.mean()) if accepted_correct.size else 0.0,
        "mean_confidence": float(max_prob.mean()),
        "mean_entropy": float(entropy.mean()),
    }


def per_recording_rows(
    dataset: RadarWindowDataset,
    probs: np.ndarray,
    labels: np.ndarray,
) -> list[dict]:
    preds = probs.argmax(axis=1)
    confidences = probs.max(axis=1)
    buckets: dict[str, list[int]] = {}
    for (key, _), label, pred, confidence in zip(
        dataset.samples, labels, preds, confidences, strict=True
    ):
        buckets.setdefault(key, []).append(int(pred == label))
    rows = []
    for key, correct in sorted(buckets.items()):
        recording = dataset.loaded[key].recording
        rows.append(
            {
                "recording": key,
                "class": recording.class_name,
                "frames": len(correct),
                "accuracy": float(np.mean(correct)),
                "mean_confidence": float(
                    np.mean([confidences[i] for i, (k, _) in enumerate(dataset.samples) if k == key])
                ),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_confusion(matrix: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), [c.upper() for c in CLASSES])
    ax.set_yticks(range(len(CLASSES)), [c.upper() for c in CLASSES])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Recording-level test confusion matrix")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_history(history: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_acc"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_acc"] for row in history], label="val")
    axes[1].plot(epochs, [row["val_f1"] for row in history], label="val macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Accuracy / F1")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=int, default=1, choices=(1, 3, 5))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--max-class-weight", type=float, default=20.0)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--rebuild-split", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-recordings", type=int, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    recordings = discover_recordings(args.data_dir)
    if not recordings:
        print(f"No recordings found under {args.data_dir}")
        return 2
    if args.limit_recordings:
        recordings = dict(list(recordings.items())[: args.limit_recordings])
    print(f"Recordings: {len(recordings)}")

    split = ensure_split(
        recordings,
        args.split_path,
        rebuild=args.rebuild_split,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    print(
        "Split recordings: "
        f"train={len(split['train'])} val={len(split['val'])} test={len(split['test'])}"
    )
    print(f"Split classes: {split['class_counts']}")

    needed = split["train"] + split["val"] + split["test"]
    loaded = load_dataset(recordings, args.cache_dir, keys=needed)

    train_ds = RadarWindowDataset(
        loaded,
        split["train"],
        sequence_length=args.sequence,
        train=True,
        abs_min=DEFAULT_ABS_MIN,
        abs_max=DEFAULT_ABS_MAX,
        seed=args.seed,
    )
    val_ds = RadarWindowDataset(
        loaded,
        split["val"],
        sequence_length=args.sequence,
        train=False,
        abs_min=DEFAULT_ABS_MIN,
        abs_max=DEFAULT_ABS_MAX,
    )
    test_ds = RadarWindowDataset(
        loaded,
        split["test"],
        sequence_length=args.sequence,
        train=False,
        abs_min=DEFAULT_ABS_MIN,
        abs_max=DEFAULT_ABS_MAX,
    )
    print(
        f"Samples: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
        f"sequence={args.sequence}"
    )

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    in_channels = 2 * args.sequence
    model = build_model(
        in_channels=in_channels,
        num_classes=len(CLASSES),
        width=args.width,
        dropout=args.dropout,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {params:,} ({trainable:,} trainable)")

    weights = class_weights(train_ds, max_weight=args.max_class_weight).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model_version = f"aegis-rd-v2-{args.sequence}f"
    model_dir = args.model_dir
    eval_dir = args.eval_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / f"{model_version}.pt"

    best_f1 = -1.0
    best_epoch = -1
    patience = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, use_amp
        )
        val_logits, val_labels, val_loss = collect_logits(model, val_loader, device)
        val_probs = softmax(val_logits)
        val_preds = val_probs.argmax(axis=1)
        val_acc = float((val_preds == val_labels).mean())
        val_f1 = float(f1_score(val_labels, val_preds, average="macro"))
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"epoch {epoch:03d} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} f1 {val_f1:.4f}",
            flush=True,
        )

        if val_f1 > best_f1 + 1e-5:
            best_f1 = val_f1
            best_epoch = epoch
            patience = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "in_channels": in_channels,
                        "num_classes": len(CLASSES),
                        "width": args.width,
                        "dropout": args.dropout,
                    },
                    "classes": list(CLASSES),
                    "sequence_length": args.sequence,
                    "abs_min": DEFAULT_ABS_MIN,
                    "abs_max": DEFAULT_ABS_MAX,
                    "model_version": model_version,
                    "epoch": epoch,
                    "val_f1": val_f1,
                },
                checkpoint_path,
            )
        else:
            patience += 1
            if patience >= args.patience:
                print(f"Early stopping at epoch {epoch} (best {best_epoch})")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    val_logits, val_labels, _ = collect_logits(model, val_loader, device)
    temperature = calibrate_temperature(val_logits, val_labels)
    val_probs = softmax(val_logits, temperature)
    threshold = float(np.quantile(val_probs.max(axis=1), 0.05))

    test_logits, test_labels, test_loss = collect_logits(model, test_loader, device)
    test_probs = softmax(test_logits, temperature)
    test_metrics = metrics_from_probs(
        test_probs,
        test_labels,
        temperature=temperature,
        threshold=threshold,
    )
    test_metrics["loss"] = float(test_loss)
    test_metrics["best_epoch"] = best_epoch
    test_metrics["best_val_f1"] = best_f1
    test_metrics["test_samples"] = int(len(test_labels))

    rows = per_recording_rows(test_ds, test_probs, test_labels)
    write_csv(eval_dir / f"{model_version}_per_recording.csv", rows)

    preds = test_probs.argmax(axis=1)
    prediction_rows = []
    for (key, frame_index), label, pred, confidence in zip(
        test_ds.samples, test_labels, preds, test_probs.max(axis=1), strict=True
    ):
        prediction_rows.append(
            {
                "recording": key,
                "frame_index": frame_index,
                "true": CLASSES[int(label)],
                "predicted": CLASSES[int(pred)],
                "confidence": float(confidence),
                "correct": int(label == pred),
            }
        )
    write_csv(eval_dir / f"{model_version}_predictions.csv", prediction_rows)

    report_text = classification_report(
        test_labels,
        preds,
        target_names=[c.upper() for c in CLASSES],
        digits=4,
        zero_division=0,
    )
    (eval_dir / f"{model_version}_classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    plot_confusion(
        np.asarray(test_metrics["confusion_matrix"]),
        eval_dir / f"{model_version}_confusion.png",
    )
    plot_history(history, eval_dir / f"{model_version}_training.png")
    (eval_dir / f"{model_version}_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    checkpoint.update(
        {
            "temperature": temperature,
            "uncertainty_threshold": threshold,
            "metrics": jsonable(test_metrics),
        }
    )
    torch.save(checkpoint, checkpoint_path)

    metadata = {
        "model_version": model_version,
        "architecture": "RadarCNN",
        "framework": "pytorch",
        "input": {
            "channels": in_channels,
            "height": 11,
            "width": 61,
            "sequence_length": args.sequence,
            "layout": "2T x 11 x 61 (per-frame min-max + absolute dBm)",
        },
        "classes": list(CLASSES),
        "normalization": {
            "abs_min": DEFAULT_ABS_MIN,
            "abs_max": DEFAULT_ABS_MAX,
            "local": "per-frame min-max",
            "absolute": "linear dBm scaling",
        },
        "temperature": temperature,
        "uncertainty": {
            "max_prob_threshold": threshold,
            "method": "validation 5th percentile (95% target coverage)",
        },
        "training": {
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "width": args.width,
            "dropout": args.dropout,
            "seed": args.seed,
            "device": str(device),
            "duration_seconds": round(time.time() - started, 1),
            "parameters": params,
            "trainable_parameters": trainable,
            "class_weights": weights.detach().cpu().tolist(),
            "max_class_weight": args.max_class_weight,
        },
        "metrics": test_metrics,
        "split": {
            "path": str(args.split_path),
            "recording_counts": split["recording_counts"],
            "class_counts": split["class_counts"],
            "split_unit": split.get("split_unit", "session_group"),
            "seed": split.get("seed", args.seed),
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    (model_dir / f"{model_version}_metadata.json").write_text(
        json.dumps(jsonable(metadata), indent=2), encoding="utf-8"
    )

    print("\nTest metrics")
    print(f"  accuracy:      {test_metrics['accuracy']:.4f}")
    print(f"  macro F1:      {test_metrics['macro_f1']:.4f}")
    print(f"  accepted acc:  {test_metrics['accepted_accuracy']:.4f} "
          f"(coverage {test_metrics['coverage']:.3f})")
    print(f"  temperature:   {temperature:.3f}")
    print(f"  threshold:     {threshold:.4f}")
    print(f"  checkpoint:    {checkpoint_path}")
    print(f"  metadata:      {model_dir / f'{model_version}_metadata.json'}")
    print(f"  duration:      {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
