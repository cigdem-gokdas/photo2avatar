"""Drop the log lines that native libraries (ONNX Runtime, MediaPipe/LiteRT) write straight to fd 2."""

from __future__ import annotations

import os
import sys
import threading

NOISE = (b"INFO:", b"I0000", b"W0000", b"WARNING: All log messages")
NOISE_IN = (b"onnxruntime:Default", b"device_discovery.cc", b"Sparsity tensors may not")


def is_noise(line: bytes) -> bool:
    s = line.lstrip(b"\x1b[0123456789;m")
    return s.startswith(NOISE) or any(n in line for n in NOISE_IN)


def filter_stderr() -> None:
    """Route fd 2 through a filter; Python's own sys.stderr keeps a direct line to the terminal."""
    try:
        sys.stderr.flush()
        keep = os.dup(2)
        r, w = os.pipe()
    except OSError:
        return
    os.dup2(w, 2)
    os.close(w)
    sys.stderr = open(keep, "w", buffering=1, encoding="utf-8", errors="replace", closefd=False)

    def pump():
        with os.fdopen(r, "rb") as f:
            for line in f:
                if not is_noise(line):
                    os.write(keep, line)

    threading.Thread(target=pump, daemon=True).start()
