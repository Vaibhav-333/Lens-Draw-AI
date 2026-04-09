"""
gesture_trainer.py  —  collect training data and train the gesture LSTM.

Usage:
    python gesture_trainer.py --collect --gesture draw
    python gesture_trainer.py --collect --gesture pinch
    python gesture_trainer.py --collect --gesture grab
    python gesture_trainer.py --collect --gesture crush
    python gesture_trainer.py --collect --gesture idle
    python gesture_trainer.py --train
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from loguru import logger

from gesture_model import GestureLSTM, GESTURE_CLASSES, SEQ_LEN, NUM_CLASSES
from hand_tracker import HandTracker

DATA_DIR = Path("data/gestures")
MODEL_PATH = Path("models/gesture_lstm.pth")
SAMPLES_PER_CLASS = 200
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-3

VALID_GESTURES = list(GESTURE_CLASSES.values())
GESTURE_TO_IDX = {v: k for k, v in GESTURE_CLASSES.items()}


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def collect(gesture: str) -> None:
    if gesture not in VALID_GESTURES:
        logger.error(f"Unknown gesture '{gesture}'. Choose from: {VALID_GESTURES}")
        sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / f"{gesture}.npy"

    tracker = HandTracker()
    collected: list[np.ndarray] = []

    # Load existing samples if present so we can top up
    if out_path.exists():
        existing = np.load(out_path)
        collected.extend(existing)
        logger.info(f"Loaded {len(existing)} existing samples for '{gesture}'")

    logger.info(f"Collecting {SAMPLES_PER_CLASS} samples for gesture: {gesture.upper()}")
    logger.info("Get into position... starting in 3 seconds.")
    time.sleep(3)

    window: list[list[float]] = []
    sample_count = 0

    while sample_count < SAMPLES_PER_CLASS:
        data = tracker.get_frame_data()
        if data is None or not data["landmarks"]:
            continue

        flat = np.array(data["landmarks"]).flatten().tolist()
        window.append(flat)

        if len(window) >= SEQ_LEN:
            collected.append(np.array(window[-SEQ_LEN:], dtype=np.float32))
            sample_count += 1
            if sample_count % 10 == 0:
                logger.info(f"  {sample_count}/{SAMPLES_PER_CLASS} samples collected")
            window = window[1:]  # slide by 1 for overlapping windows

    tracker.release()

    arr = np.stack(collected)  # (N, SEQ_LEN, 63)
    np.save(out_path, arr)
    logger.success(f"Saved {len(arr)} total samples to {out_path}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train() -> None:
    if not DATA_DIR.exists():
        logger.error("No data found. Run --collect first.")
        sys.exit(1)

    npy_files = list(DATA_DIR.glob("*.npy"))
    if not npy_files:
        logger.error(f"No .npy files in {DATA_DIR}")
        sys.exit(1)

    X_all: list[np.ndarray] = []
    y_all: list[int] = []

    for f in npy_files:
        gesture_name = f.stem
        if gesture_name not in GESTURE_TO_IDX:
            logger.warning(f"Skipping unknown file {f.name}")
            continue
        data = np.load(f)          # (N, SEQ_LEN, 63)
        label = GESTURE_TO_IDX[gesture_name]
        X_all.append(data)
        y_all.extend([label] * len(data))
        logger.info(f"  Loaded {len(data)} samples for '{gesture_name}'")

    X = np.concatenate(X_all, axis=0).astype(np.float32)
    y = np.array(y_all, dtype=np.int64)
    logger.info(f"Total dataset: {len(X)} samples, {NUM_CLASSES} classes")

    # --- 80/20 split (no sklearn dependency) ---
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    split = int(0.8 * len(idx))
    train_idx, val_idx = idx[:split], idx[split:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = GestureLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    logger.info(f"Training for {EPOCHS} epochs...")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        correct = 0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
            correct += (logits.argmax(dim=1) == yb).sum().item()

        train_acc = correct / len(X_train)

        model.eval()
        val_correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                val_correct += (model(xb).argmax(dim=1) == yb).sum().item()
        val_acc = val_correct / len(X_val)

        logger.info(
            f"Epoch {epoch:02d}/{EPOCHS}  "
            f"loss={total_loss/len(X_train):.4f}  "
            f"train_acc={train_acc:.3f}  "
            f"val_acc={val_acc:.3f}"
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    logger.success(f"Model saved to {MODEL_PATH}")
    logger.success(f"Final validation accuracy: {val_acc:.3f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Lens-Draw-AI gesture trainer")
    parser.add_argument("--collect", action="store_true", help="Collect training samples")
    parser.add_argument("--gesture", type=str, default="", help="Gesture name to collect")
    parser.add_argument("--train", action="store_true", help="Train LSTM from collected data")
    args = parser.parse_args()

    if args.collect:
        if not args.gesture:
            logger.error("--collect requires --gesture <name>")
            sys.exit(1)
        collect(args.gesture)
    elif args.train:
        train()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
