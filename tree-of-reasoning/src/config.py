"""Validated, portable configuration for the public tree builder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class TreeConfig:
    method: Literal["tau", "adaptive"] = "tau"
    tau: float = 0.01
    max_depth: int = 16
    max_nodes: int = 10000
    batch_size: int = 4
    initial_width: int = 4
    width_growth: float = 2.0
    depth_scale: float = 10.0
    stop: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.method not in {"tau", "adaptive"}:
            raise ValueError("method must be 'tau' or 'adaptive'")
        for name in ("max_depth", "max_nodes", "batch_size", "initial_width"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("tau", "width_growth", "depth_scale"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 < self.tau <= 1:
            raise ValueError("tau must be in (0, 1]")
        if self.width_growth < 0 or self.depth_scale <= 0:
            raise ValueError("width_growth must be non-negative and depth_scale positive")
        if not isinstance(self.stop, (tuple, list)) or any(
            not isinstance(s, str) or not s for s in self.stop
        ):
            raise ValueError("stop must be a sequence of non-empty strings")
        object.__setattr__(self, "stop", tuple(self.stop))
