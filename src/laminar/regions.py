# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The readout of a region (Section 2.1): from the regional state S(A) = sum of z_i over A and the transcript count
n(A), the regional embedding Phi(A) = S(A) / ||S(A)|| and the directional coherence R(A) = ||S(A)|| / n(A).
"""
from __future__ import annotations

import numpy as np


def direction(s: np.ndarray, n: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """``(Phi, R)`` of regional states ``s`` (regions x d) with transcript counts ``n``: Phi = S / ||S|| (zero where
    S = 0) and R = ||S|| / n in [0, 1] (zero where n = 0).

    Example:
        >>> import numpy as np
        >>> from laminar.regions import direction
        >>> phi, r = direction(np.array([[3.0, 4.0]]), np.array([10]))
        >>> phi.round(1).tolist(), r.round(2).tolist()
        ([[0.6, 0.8]], [0.5])
    """
    s = np.asarray(s, np.float64)
    norm = np.linalg.norm(s, axis=-1, keepdims=True)
    phi = np.where(norm > eps, s / np.maximum(norm, eps), 0.0)
    r = np.clip(norm[..., 0] / np.maximum(np.asarray(n, np.float64), 1.0), 0.0, 1.0)
    return phi.astype(np.float32), np.where(np.asarray(n) > 0, r, 0.0).astype(np.float32)
