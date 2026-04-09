from collections import deque
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

GESTURE_CLASSES = {0: "draw", 1: "pinch", 2: "grab", 3: "crush", 4: "idle"}
INPUT_SIZE = 63      # 21 landmarks × 3 coords
HIDDEN_SIZE = 128
NUM_LAYERS = 2
SEQ_LEN = 15
NUM_CLASSES = 5


class GestureLSTM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=0.3,
            batch_first=True,
        )
        self.classifier = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, 63)
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])  # last timestep only


class GestureBuffer:
    """Rolling window of landmark frames fed into the LSTM for live inference."""

    def __init__(self) -> None:
        self._buf: deque[list[float]] = deque(maxlen=SEQ_LEN)

    def push(self, landmarks_flat: list[float]) -> bool:
        """Append one frame. Returns True once the buffer is full."""
        self._buf.append(landmarks_flat)
        return len(self._buf) == SEQ_LEN

    def infer(self, model: GestureLSTM) -> tuple[str, float]:
        """Run inference. Call only after push() returns True."""
        seq = torch.tensor(list(self._buf), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = model(seq)
            probs = F.softmax(logits, dim=-1).squeeze(0)
        idx = int(probs.argmax())
        return GESTURE_CLASSES[idx], float(probs[idx])

    def reset(self) -> None:
        self._buf.clear()
