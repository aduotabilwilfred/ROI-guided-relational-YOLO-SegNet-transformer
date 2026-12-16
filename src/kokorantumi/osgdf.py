"""Savitzky-Golay denoising with an optimiser-chosen window and order.

The paper's fitness (Eq. 1) is maximised by not filtering at all. Here the
objective is the noise reduction in dB, accepted only while edges survive.
"""

from __future__ import annotations

import math

import numpy as np

from data.osgdf_preprocessing import (
    TunicateSwarmOptimizer,
    apply_sg_filter,
    edge_preservation_index,
    estimate_noise_sigma,
)

WINDOWS = (5, 7, 9, 11, 13, 15)
ORDERS = (2, 3, 4)
MIN_EDGE_PRESERVATION = 0.90


def score(images, window: int, order: int, mode: str = "2d") -> tuple[float, float]:
    """Mean (noise reduction in dB, edge preservation) over the images."""
    gains, edges = [], []
    for image in images:
        out = apply_sg_filter(image, window, order, mode)
        before = estimate_noise_sigma(image)
        after = estimate_noise_sigma(out)
        gains.append(20 * math.log10((before + 1e-6) / (after + 1e-6)))
        edges.append(edge_preservation_index(image, out))
    return float(np.mean(gains)), float(np.mean(edges))


def fitness(gain: float, edges: float, floor: float = MIN_EDGE_PRESERVATION) -> float:
    """Noise reduction if edges survive; otherwise strongly negative."""
    return gain if edges >= floor else -1000.0 * (floor - edges)


def calibrate(
    images, agents: int = 10, iterations: int = 20, seed: int = 42, mode: str = "2d"
) -> dict:
    """Pick (window, order) with the Tunicate Swarm Algorithm and check it
    against the exhaustive grid, which is cheap: only 18 combinations."""
    table = {(w, p): score(images, w, p, mode) for w in WINDOWS for p in ORDERS}

    def snap(position):
        window = min(WINDOWS, key=lambda w: abs(w - position[0]))
        order = min(ORDERS, key=lambda p: abs(p - position[1]))
        return window, order

    swarm = TunicateSwarmOptimizer(
        lambda position: fitness(*table[snap(position)]),
        bounds=[(WINDOWS[0], WINDOWS[-1]), (ORDERS[0], ORDERS[-1])],
        n_agents=agents,
        n_iterations=iterations,
        seed=seed,
        verbose=False,
    )
    position, value = swarm.optimize()
    window, order = snap(position)
    best_grid = max(table, key=lambda key: fitness(*table[key]))
    return {
        "mode": mode,
        "window": window,
        "order": order,
        "fitness": value,
        "noise_reduction_db": table[(window, order)][0],
        "edge_preservation": table[(window, order)][1],
        "grid_window": best_grid[0],
        "grid_order": best_grid[1],
        "grid_fitness": fitness(*table[best_grid]),
    }
