"""Run setup shared by the experiment scripts."""

from __future__ import annotations

import logging
import sys
import time

import torch


class _ElapsedFormatter(logging.Formatter):
    def __init__(self):
        super().__init__()
        self.start = time.time()

    def format(self, record: logging.LogRecord) -> str:
        return f"[{time.time() - self.start:6.0f}s] {record.getMessage()}"


def setup(threads: int = 8, level: int = logging.INFO) -> logging.Logger:
    """Log to stdout with elapsed seconds and limit CPU threads. Returns the root logger."""
    torch.set_num_threads(threads)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_ElapsedFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    return root
