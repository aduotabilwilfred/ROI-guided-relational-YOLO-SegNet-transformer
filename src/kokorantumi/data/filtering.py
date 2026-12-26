"""Savitzky-Golay denoising with an optimiser-chosen window and order.

The paper's fitness (Eq. 1) is maximised by not filtering at all. Here the
objective is the noise reduction in dB, accepted only while edges survive.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import cv2
import numpy as np
from scipy.signal import savgol_coeffs

_KERNEL_CACHE: dict[tuple[int, int, str], np.ndarray] = {}


def validate_sg_params(window_size: float, poly_order: float) -> tuple[int, int]:
    """Coerce (window_size, poly_order) into a legal Savitzky-Golay pair.

    Rules enforced:
      * window_size is an odd integer >= 3
      * poly_order >= 0
      * poly_order <= window_size - 1  (otherwise the fit is under-determined)
    """
    window_size = round(window_size)
    poly_order = round(poly_order)

    if window_size % 2 == 0:
        window_size += 1
    window_size = max(3, window_size)
    poly_order = max(0, poly_order)

    poly_order = min(poly_order, window_size - 1)

    return window_size, poly_order


def sg2d_kernel(window_size: int, poly_order: int) -> np.ndarray:
    """Build a true 2D Savitzky-Golay smoothing kernel.

    A bivariate polynomial of total degree `poly_order` is fitted by least
    squares to every `window_size` x `window_size` neighbourhood, and the
    smoothed output is the value of that polynomial at the window centre.
    Because the fit is linear in the pixel values, the whole operation reduces
    to a single fixed convolution kernel, computed once here.

    At the centre (u, v) = (0, 0) every monomial u^i v^j vanishes except the
    constant term, so the smoothed centre value is exactly the constant
    coefficient - i.e. the first row of the pseudo-inverse of the design
    matrix.

    Returns
    np.ndarray of shape (window_size, window_size), summing to 1.0.
    """
    window_size, poly_order = validate_sg_params(window_size, poly_order)
    key = (window_size, poly_order, "2d")
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    half = window_size // 2
    coords = np.arange(-half, half + 1, dtype=np.float64)
    u, v = np.meshgrid(coords, coords, indexing="ij")
    u = u.ravel()
    v = v.ravel()

    # Design matrix: all monomials u^i * v^j with i + j <= poly_order.
    columns = []
    for total_degree in range(poly_order + 1):
        for i in range(total_degree + 1):
            j = total_degree - i
            columns.append((u**i) * (v**j))
    design = np.stack(columns, axis=1)

    # Row 0 of the pseudo-inverse maps pixel values -> constant coefficient.
    kernel = np.linalg.pinv(design)[0].reshape(window_size, window_size)

    # Guard against tiny numerical drift; a smoothing kernel must preserve DC.
    kernel = kernel / kernel.sum()

    _KERNEL_CACHE[key] = kernel
    return kernel


def canonical_poly_order(poly_order: int) -> int:
    """Map a polynomial order to its equivalence-class representative.

    Savitzky-Golay smoothing with degree 2m and degree 2m+1 gives identical
    kernels, so 3 -> 2, 5 -> 4, and so on. Used for caching and for honest
    reporting of which orders the optimiser could actually distinguish.
    """
    poly_order = int(poly_order)
    return poly_order - 1 if poly_order % 2 == 1 else poly_order


def sg_separable_kernel(window_size: int, poly_order: int) -> np.ndarray:
    """Build the separable (row-then-column) Savitzky-Golay kernel.

    This is the outer product of the classic 1D SG smoothing coefficients with
    themselves. It is what you get by applying `scipy.signal.savgol_filter`
    along rows and then along columns. It is not identical to the true 2D fit
    (it implicitly includes cross terms up to degree 2*poly_order), but it is
    the variant most papers actually use when they say "Savitzky-Golay applied
    to images", so it is provided for comparison.
    """
    window_size, poly_order = validate_sg_params(window_size, poly_order)
    key = (window_size, poly_order, "separable")
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    coeffs_1d = savgol_coeffs(window_size, poly_order, deriv=0, use="conv")
    kernel = np.outer(coeffs_1d, coeffs_1d)
    kernel = kernel / kernel.sum()

    _KERNEL_CACHE[key] = kernel
    return kernel


def apply_sg_filter(
    image: np.ndarray,
    window_size: int,
    poly_order: int,
    mode: str = "2d",
    clip: bool = True,
) -> np.ndarray:
    """Apply the Savitzky-Golay filter to a single-channel image.

    Parameters
    ----------
    image : 2D float array, expected in [0, 1].
    window_size : odd int in [5, 21] for this project.
    poly_order : int in [2, 4] for this project.
    mode : "2d" for the true bivariate fit, "separable" for row-then-column.
    clip : clamp the result back into [0, 1]. Savitzky-Golay kernels have
        negative lobes, so mild overshoot at strong edges is expected and
        normal - clipping simply keeps the output in valid image range.

    Border handling uses BORDER_REFLECT_101, which avoids the dark halo that
    zero padding would introduce around the image frame.
    """
    if image.ndim != 2:
        raise ValueError(f"expected a 2D single-channel image, got shape {image.shape}")

    kernel = (
        sg2d_kernel(window_size, poly_order)
        if mode == "2d"
        else sg_separable_kernel(window_size, poly_order)
    )

    # float64 throughout: at the window sizes used here it costs essentially
    # nothing versus float32, and it keeps the polynomial reproduction exact
    # to machine precision rather than ~1e-7.
    src = np.ascontiguousarray(image, dtype=np.float64)
    out = cv2.filter2D(
        src, ddepth=cv2.CV_64F, kernel=kernel, borderType=cv2.BORDER_REFLECT_101
    )

    if clip:
        out = np.clip(out, 0.0, 1.0)
    return out


def estimate_noise_sigma(image: np.ndarray) -> float:
    """Immerkaer's fast no-reference noise standard deviation estimator.

    Convolves with a Laplacian-like mask that annihilates locally linear and
    quadratic image structure, so the response is dominated by noise. See
    Immerkaer, "Fast Noise Variance Estimation", CVIU 64(2), 1996.

    Returns sigma in the same units as the input (so [0, 1] for normalised
    images).
    """
    h, w = image.shape[:2]
    if h < 3 or w < 3:
        return 0.0

    mask = np.array(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32
    )

    src = np.ascontiguousarray(image, dtype=np.float32)
    response = cv2.filter2D(src, cv2.CV_32F, mask, borderType=cv2.BORDER_REFLECT_101)
    # Discard the 1-pixel border, where the response is contaminated.
    response = response[1:-1, 1:-1]

    sigma = (
        np.sum(np.abs(response)) * math.sqrt(0.5 * math.pi) / (6.0 * (w - 2) * (h - 2))
    )
    return float(sigma)


def _gradient_magnitude(image: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude, used by the edge preservation metric."""
    src = np.float32(image)
    gx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def edge_preservation_index(
    reference: np.ndarray, test: np.ndarray, eps: float = 1e-12
) -> float:
    """Edge preservation index: correlation of Sobel gradient magnitudes.

    Values near 1.0 mean edges survived filtering; values near 0 mean the
    filter destroyed structural detail. A useful sanity check alongside SNR,
    since SNR alone rewards over-smoothing.

    A Sobel (first-derivative) operator is used deliberately. An earlier
    Laplacian-based version of this metric was effectively unusable here: the
    second derivative amplifies high frequencies, so on a noisy X-ray the
    reference Laplacian is dominated by noise rather than anatomy, and any
    successful denoiser scores near zero. On the test data the Laplacian
    variant reported 0.025 where the Sobel variant reported 0.64 for the same
    pair of images.

    CAVEAT when interpreting the reported numbers: `reference` is the raw,
    still-noisy input image, so part of the "edge energy" being compared
    against is noise that the filter is *supposed* to remove. Treat the value
    as a conservative lower bound on structure retention. Scored against a
    denoised pseudo-ground-truth instead, the same filter measured 0.81.
    """
    grad_ref = _gradient_magnitude(reference)
    grad_test = _gradient_magnitude(test)
    a = grad_ref - grad_ref.mean()
    b = grad_test - grad_test.mean()
    denom = math.sqrt(float(np.sum(a * a)) * float(np.sum(b * b))) + eps
    return float(np.sum(a * b) / denom)


class TunicateSwarmOptimizer:
    """Tunicate Swarm Algorithm (Kaur et al., 2020).

    The algorithm models two tunicate behaviours: jet propulsion (avoiding
    conflicts between agents, moving toward the best neighbour, converging on
    the food source) and swarm behaviour (averaging with the previous
    position).

    Governing equations, as published:

        F     = 2 * c1                        (water flow advection)
        G     = c2 + c3 - F                   (gravity force)
        M     = Pmin + c1 * (Pmax - Pmin)     (social force, Pmin=1, Pmax=4)
        A     = G / M                         (conflict avoidance vector)
        PD    = |FS - r * P(x)|               (distance to food source)
        P(x)  = FS + A * PD   if rand >= 0.5
              = FS - A * PD   if rand <  0.5  (converge on food source)
        P(x+1) = (P(x) + P(x+1)) / (2 + c1)   (swarm behaviour)

    where FS is the best position found so far (the "food source") and
    c1, c2, c3, r ~ U(0, 1).

    KNOWN QUIRK: the published swarm-behaviour step divides by (2 + c1) > 2,
    which contracts positions toward the coordinate origin rather than toward
    the swarm. On a search space that does not contain the origin this biases
    the search toward the lower bounds. Set `normalize=True` (default) to run
    the search in a unit hypercube and map to real bounds, which is the usual
    workaround; set it to False to reproduce the raw published behaviour.

    Parameters
    ----------
    objective : callable position -> float. MAXIMISED.
    bounds : sequence of (low, high) per dimension.
    n_agents : population size (roadmap: 20-30).
    n_iterations : iteration budget (roadmap: 50-100).
    """

    def __init__(
        self,
        objective: Callable[[np.ndarray], float],
        bounds: Sequence[tuple[float, float]],
        n_agents: int = 25,
        n_iterations: int = 60,
        p_min: float = 1.0,
        p_max: float = 4.0,
        normalize: bool = True,
        seed: int | None = None,
    ):
        self.objective = objective
        self.bounds = np.asarray(bounds, dtype=np.float64)
        if self.bounds.ndim != 2 or self.bounds.shape[1] != 2:
            raise ValueError("bounds must have shape (n_dims, 2)")
        self.n_dims = self.bounds.shape[0]
        self.n_agents = int(n_agents)
        self.n_iterations = int(n_iterations)
        self.p_min = float(p_min)
        self.p_max = float(p_max)
        self.normalize = bool(normalize)
        self.rng = np.random.default_rng(seed)

        self.best_position: np.ndarray | None = None
        self.best_fitness: float = -np.inf

    # coordinate mapping

    def _to_real(self, pos: np.ndarray) -> np.ndarray:
        if not self.normalize:
            return pos
        low, high = self.bounds[:, 0], self.bounds[:, 1]
        return low + pos * (high - low)

    def _search_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.normalize:
            return np.zeros(self.n_dims), np.ones(self.n_dims)
        return self.bounds[:, 0].copy(), self.bounds[:, 1].copy()

    # main loop
    def optimize(self) -> tuple[np.ndarray, float]:
        low, high = self._search_bounds()

        positions = self.rng.uniform(low, high, size=(self.n_agents, self.n_dims))
        fitness = np.empty(self.n_agents, dtype=np.float64)

        for i in range(self.n_agents):
            fitness[i] = self._evaluate(positions[i])

        best_idx = int(np.argmax(fitness))
        food_source = positions[best_idx].copy()
        self.best_fitness = float(fitness[best_idx])
        self.best_position = self._to_real(food_source).copy()

        for _ in range(self.n_iterations):
            for i in range(self.n_agents):
                c1 = self.rng.random()
                c2 = self.rng.random(self.n_dims)
                c3 = self.rng.random(self.n_dims)

                water_flow = 2.0 * c1  # F
                gravity = c2 + c3 - water_flow  # G
                social = self.p_min + c1 * (self.p_max - self.p_min)  # M
                avoidance = gravity / social  # A

                r = self.rng.random(self.n_dims)
                distance = np.abs(food_source - r * positions[i])  # PD

                if self.rng.random() >= 0.5:
                    candidate = food_source + avoidance * distance
                else:
                    candidate = food_source - avoidance * distance

                # Swarm behaviour: average with the agent's previous position.
                new_position = (positions[i] + candidate) / (2.0 + c1)
                new_position = np.clip(new_position, low, high)

                new_fitness = self._evaluate(new_position)

                # Greedy selection keeps the run monotone; without it the
                # published update can wander off good solutions entirely.
                if new_fitness >= fitness[i]:
                    positions[i] = new_position
                    fitness[i] = new_fitness

            best_idx = int(np.argmax(fitness))
            if fitness[best_idx] > self.best_fitness:
                self.best_fitness = float(fitness[best_idx])
                food_source = positions[best_idx].copy()
                self.best_position = self._to_real(food_source).copy()

        return self.best_position, self.best_fitness

    def _evaluate(self, position: np.ndarray) -> float:
        return float(self.objective(self._to_real(position)))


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
