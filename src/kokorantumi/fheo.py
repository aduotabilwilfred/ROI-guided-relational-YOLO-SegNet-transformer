"""Fire Hawk + Election Optimizer hyperparameter search (Eqs. 21-26).

Fire Hawk moves follow Azizi et al. 2023 and the election moves Zhou et al.
2024, not the paper's simplified forms. The paper gives no rule for switching,
so ours uses its unused beta = 1 - (t/T)^2: a candidate takes an election
(local) move with probability 1 - beta, otherwise a fire hawk (global) move.
Search runs in [0, 1]^d and keeps a move only if it is better.
"""

from __future__ import annotations

import numpy as np


def optimise(
    fitness,
    dims: int,
    population: int = 20,
    iterations: int = 50,
    seed: int = 42,
    log=None,
) -> tuple[np.ndarray, float]:
    """Maximise fitness(position) for position in [0, 1]^dims."""
    rng = np.random.default_rng(seed)
    positions = rng.random((population, dims))  # Eq. 21 with its missing "+"
    values = np.array([fitness(p) for p in positions], float)

    for t in range(1, iterations + 1):
        beta = 1 - (t / iterations) ** 2  # Eq. 26
        order = np.argsort(-values)
        positions, values = positions[order], values[order]
        best, mean = positions[0].copy(), positions.mean(axis=0)
        hawks = positions[: max(1, population // 5)].copy()
        owner = np.argmin(
            np.linalg.norm(positions[:, None] - hawks[None], axis=2), axis=1
        )  # Eq. 22: each prey belongs to its nearest hawk
        for i in range(population):
            x = positions[i]
            r = rng.random((2, dims))
            if rng.random() < 1 - beta:
                if rng.random() < 0.5:  # televised debate
                    rival = positions[rng.integers(population)]
                    child = best + r[0] * (best - rng.uniform(0, 2) * rival)
                else:  # campaign speech
                    child = best + (mean - best) * beta * r[0]
            elif i < len(hawks):  # fire hawk
                child = x + r[0] * best - r[1] * hawks[rng.integers(len(hawks))]
            else:  # prey, inside or outside its territory
                territory = positions[owner == owner[i]].mean(axis=0)
                if rng.random() < 0.5:
                    child = x + r[0] * hawks[owner[i]] - r[1] * territory
                else:
                    child = x + r[0] * hawks[rng.integers(len(hawks))] - r[1] * mean
            child = np.clip(child, 0, 1)
            value = fitness(child)
            if value > values[i]:
                positions[i], values[i] = child, value
        if log:
            log(t, float(values.max()))
    best_index = int(values.argmax())
    return positions[best_index], float(values[best_index])


def decode(position) -> dict:
    """The paper's four hyperparameters and ranges."""
    u = np.clip(position, 0, 1)

    def pick(x, options):
        return options[min(int(x * len(options)), len(options) - 1)]

    return {
        "lr": float(f"{10 ** (-5 + 3 * u[0]):.3g}"),
        "batch_size": pick(u[1], (8, 16, 24, 32)),
        "dropout": round(float(0.1 + 0.4 * u[2]), 2),
        "embed_dim": pick(u[3], (128, 192, 256, 384, 512)),
    }
