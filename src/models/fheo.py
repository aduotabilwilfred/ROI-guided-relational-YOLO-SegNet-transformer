from __future__ import annotations

import inspect
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Param:
    """
    One searchable hyperparameter with bounds and an optional integer/log form.
    """

    name: str
    low: float
    high: float
    is_int: bool = False
    log_scale: bool = False
    multiple_of: int = 1

    def decode(self, unit: float) -> float:
        """
        Map a value in [0, 1] to the parameter's range.
        """
        unit = float(np.clip(unit, 0.0, 1.0))
        if self.log_scale:
            lo, hi = np.log10(self.low), np.log10(self.high)
            val = 10 ** (lo + unit * (hi - lo))
        else:
            val = self.low + unit * (self.high - self.low)
        if self.is_int:
            val = round(val)
            if self.multiple_of > 1:
                val = int(round(val / self.multiple_of) * self.multiple_of)
                val = int(np.clip(val, self.low, self.high))
        return val


@dataclass
class SearchSpace:
    params: list[Param]

    def decode(self, vector: np.ndarray) -> dict[str, float]:
        return {p.name: p.decode(vector[i]) for i, p in enumerate(self.params)}

    @property
    def dim(self) -> int:
        return len(self.params)


def default_search_space() -> SearchSpace:
    """
    The paper's stated FHEO search ranges (Eqs. text): lr 1e-5..1e-2,
    batch 8..32 (capped at 12 here for GPU memory), dropout 0.1..0.5,
    embedding dim 128..512, plus the BCE pos_weight (2..55), which the
    paper does not tune.
    """
    return SearchSpace(
        [
            Param("lr", 1e-5, 1e-2, log_scale=True),
            # Hardware cap, not the paper's choice: the paper searches 8-32.
            # The head needs about 0.65 GB per image at embed_dim 512 (CPU
            # estimate), and the yolov8s detector shares the 15 GB T4, so
            # batch 16 at large embed_dim is too close to the limit; 8-12 fits.
            Param("batch_size", 8, 12, is_int=True),
            Param("dropout", 0.1, 0.5),
            # Multiples of 8: the RTrB needs embed_dim divisible by num_heads.
            Param("embed_dim", 128, 512, is_int=True, multiple_of=8),
            # Deviation: the paper does not tune the BCE weight on tumour
            # pixels. 55 (the fixed value so far) prevents collapse to empty
            # masks but drives false alarms; search 2-55 log-uniform per fold.
            Param("pos_weight", 2.0, 55.0, log_scale=True),
        ]
    )


@dataclass
class FHEOConfig:
    population: int = 20
    iterations: int = 50
    fire_hawk_fraction: float = 0.5
    seed: int = 42


@dataclass
class FHEOResult:
    best_vector: np.ndarray
    best_params: dict[str, float]
    best_fitness: float
    history: list[float] = field(default_factory=list)


class FHEO:
    """
    Fire Hawk + Election Optimizer over a unit hypercube [0,1]^dim.

    fitness(params) -> score to MAXIMISE (e.g. validation Dice). The optimiser
    works in normalised [0,1] space and decodes to real hyperparameters via the
    search space, so all parameters are handled uniformly regardless of scale.
    """

    def __init__(
        self,
        space: SearchSpace,
        fitness: Callable[[dict], float],
        cfg: FHEOConfig = None,
    ):
        self.space = space
        self.fitness = fitness
        self.cfg = cfg or FHEOConfig()
        self.rng = np.random.default_rng(self.cfg.seed)

    def _evaluate(self, vec: np.ndarray, index: int) -> float:
        params = self.space.decode(vec)
        try:
            sig = inspect.signature(self.fitness)
            takes_index = len(sig.parameters) >= 2
        except (TypeError, ValueError):
            takes_index = False
        return self.fitness(params, index) if takes_index else self.fitness(params)

    def _update_positions(self, pop: np.ndarray, fitness: np.ndarray, t: int) -> None:
        """One Fire Hawk + Election Optimizer move of the whole population."""
        n = self.cfg.population
        n_fh = max(1, int(n * self.cfg.fire_hawk_fraction))
        order = fitness.argsort()[::-1]
        fire_hawks = order[:n_fh]
        prey = order[n_fh:]
        global_best = pop[order[0]].copy()

        #  Fire Hawk phase
        for i in fire_hawks:
            other = pop[self.rng.choice(fire_hawks)]
            r1, r2 = self.rng.random(), self.rng.random()
            pop[i] = pop[i] + r1 * (global_best - pop[i]) + r2 * (other - pop[i])
            pop[i] = np.clip(pop[i], 0.0, 1.0)
        for j in prey:
            # prey move toward a safe location: the mean of the fire hawks
            safe = pop[fire_hawks].mean(axis=0)
            r = self.rng.random()
            pop[j] = np.clip(pop[j] + r * (safe - pop[j]), 0.0, 1.0)

        #   Election Optimizer refinement
        beta = 1.0 - (t / self.cfg.iterations) ** 2
        mean_pos = pop.mean(axis=0)
        for i in range(n):
            opponent = pop[self.rng.integers(n)]
            alpha = self.rng.random() * 2.0
            # opponent influence + mean influence, scaled by beta
            pop[i] = (
                pop[i]
                + self.rng.random() * (opponent - pop[i])
                + alpha * (global_best - pop[i])
                + beta * self.rng.random() * (mean_pos - pop[i])
            )
            pop[i] = np.clip(pop[i], 0.0, 1.0)

    def optimise(
        self, state_path: Path | None = None, config: dict | None = None
    ) -> FHEOResult:
        """
        Run the search; with state_path, resumable.

        The state (population, scores so far, generation, best, history and
        the optimiser's RNG state) is written atomically after every finished
        candidate and at the start of every generation. A rerun with the same
        config continues from it: finished candidates are not redone, and a
        candidate cut off mid-training is redone from scratch. Position
        updates use only this optimiser's RNG, and each candidate's fitness
        call gets its global index (generation * population + i), so a
        resumed run makes the same moves as an uninterrupted one.
        """
        n, dim = self.cfg.population, self.space.dim
        total = n * (self.cfg.iterations + 1)
        state = _load_state(state_path, config)
        if state is None:
            pop = self.rng.random((n, dim))
            gen, scores = 0, [None] * n
            best_vec, best_fit, history = None, -np.inf, []
            evaluated: list[dict] = []
            self._save(
                state_path,
                config,
                pop,
                gen,
                scores,
                best_vec,
                best_fit,
                history,
                evaluated,
            )
        else:
            self.rng.bit_generator.state = state["rng"]
            pop = np.array(state["pop"], dtype=np.float64)
            gen, scores = state["generation"], state["scores"]
            best_vec = (
                None if state["best_vec"] is None else np.array(state["best_vec"])
            )
            best_fit = state["best_fit"] if state["best_fit"] is not None else -np.inf
            history, evaluated = state["history"], state["evaluated"]
            print(f"resumed: {len(evaluated)} of {total} candidates already done")

        while True:
            for i in range(n):
                if scores[i] is not None:
                    continue
                index = gen * n + i
                scores[i] = float(self._evaluate(pop[i], index))
                evaluated.append(
                    {
                        "index": index,
                        "generation": gen,
                        "params": self.space.decode(pop[i]),
                        "fitness": scores[i],
                    }
                )
                self._save(
                    state_path,
                    config,
                    pop,
                    gen,
                    scores,
                    best_vec,
                    best_fit,
                    history,
                    evaluated,
                )

            fitness = np.array(scores, dtype=np.float64)
            it_best = int(fitness.argmax())
            if gen == 0 or fitness[it_best] > best_fit:
                best_fit = float(fitness[it_best])
                best_vec = pop[it_best].copy()
            history.append(best_fit)
            if gen == self.cfg.iterations:
                break
            self._update_positions(pop, fitness, gen)
            gen, scores = gen + 1, [None] * n
            self._save(
                state_path,
                config,
                pop,
                gen,
                scores,
                best_vec,
                best_fit,
                history,
                evaluated,
            )

        return FHEOResult(
            best_vector=best_vec,
            best_params=self.space.decode(best_vec),
            best_fitness=best_fit,
            history=history,
        )

    def _save(
        self, path, config, pop, gen, scores, best_vec, best_fit, history, evaluated
    ):
        if path is None:
            return
        state = {
            "config": config,
            "generation": gen,
            "pop": pop.tolist(),
            "scores": scores,
            "best_vec": None if best_vec is None else best_vec.tolist(),
            "best_fit": None if best_vec is None else best_fit,
            "history": history,
            "evaluated": evaluated,
            "rng": self.rng.bit_generator.state,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        os.replace(tmp, path)


def _load_state(path: Path | None, config: dict | None) -> dict | None:
    """The saved FHEO state at path, or None; refuses a different config."""
    if path is None or not Path(path).exists():
        return None
    state = json.loads(Path(path).read_text())
    if state.get("config") != config:
        raise SystemExit(
            f"{path} holds an FHEO run with different settings:\n"
            f"  saved:   {state.get('config')}\n  current: {config}\n"
            "Rerun with the saved settings to resume, or move the state file "
            "away to start a new search."
        )
    return state


def tune_relational_head(
    fold_dir,
    weights,
    base_cfg,
    device: str,
    eval_epochs: int = 10,
    cfg: FHEOConfig = None,
    space: SearchSpace = None,
    final_epochs: int = 50,
    augment: bool = True,
    state_path: Path | None = None,
) -> FHEOResult:
    """
    Run FHEO with training-based fitness on one fold.

    The fitness of a candidate is: build the head with the candidate's
    hyperparameters, train it for eval_epochs on this fold's train subsets,
    return the fold's validation Dice. The fold's test subset is never read,
    so the result is only valid for this same fold: every other fold has
    this fold's train or val images as its test set. Tune each fold
    separately and give each fold's final run its own parameters. Reduced epochs keep each evaluation affordable; the winner
    is then trained fully by the normal training loop. Each candidate also
    carries its own BCE pos_weight, which train.py then uses through
    --fheo-params, so tuning and the final run share the objective. Each candidate trains for eval_epochs with
    the first eval_epochs of the final run's cosine schedule (T_max =
    final_epochs, train.py's --epochs), so a high peak lr is judged at the
    rates it will actually run at, not decayed to zero within eval_epochs.

    This wraps the real training, so it needs a GPU and materialised fold data.
    The optimiser engine itself (FHEO class) is tested independently against
    benchmark functions.
    """
    from dataclasses import replace

    from train import accumulate_fold_dice, seed_everything, train_one_fold

    space = space or default_search_space()
    cfg = cfg or FHEOConfig()
    # Everything that decides the search; a state file saved under any other
    # settings is refused rather than mixed in.
    config = {
        "fold_dir": str(fold_dir),
        "weights": str(weights),
        "weights_bytes": Path(weights).stat().st_size,
        "fheo": asdict(cfg),
        "space": [asdict(p) for p in space.params],
        "eval_epochs": eval_epochs,
        "final_epochs": final_epochs,
        "augment": augment,
        "image_size": base_cfg.image_size,
    }

    def fitness(params: dict, index: int) -> float:
        # Seed each candidate from (search seed, candidate index): its weights,
        # shuffling and augmentation are the same whether it runs in one go or
        # after a resume.
        seed_everything(cfg.seed * 100_003 + index)
        cfg_candidate = replace(
            base_cfg,
            embed_dim=int(params["embed_dim"]),
            dropout=float(params["dropout"]),
        )
        head, detector, info = train_one_fold(
            fold_dir,
            weights,
            cfg_candidate,
            device,
            epochs=eval_epochs,
            batch_size=int(params["batch_size"]),
            lr=float(params["lr"]),
            pos_weight=float(params["pos_weight"]),
            schedule_epochs=final_epochs,
            augment=augment,
        )
        if info["best_val_dice"] is not None:
            # Best epoch's val Dice: the same selection the final run makes.
            return float(info["best_val_dice"])
        inter, pred, gt, _test_loss, _correct, _total = accumulate_fold_dice(
            head,
            detector,
            fold_dir,
            cfg_candidate,
            device,
            batch_size=int(params["batch_size"]),
            role="val",
            pos_weight=float(params["pos_weight"]),
        )
        return (2 * inter + 1e-7) / (pred + gt + 1e-7)

    return FHEO(space, fitness, cfg).optimise(state_path=state_path, config=config)


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Tune the relational head's hyperparameters with FHEO."
    )
    parser.add_argument(
        "--fold-dir",
        type=str,
        required=True,
        help="one fold's Ultralytics dir, e.g. outputs/ultralytics_folds/fold_0; "
        "the result is only for that fold's final run",
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="that fold's trained YOLO weights (best.pt)",
    )
    parser.add_argument("--output", type=str, default="outputs/fheo/best_params.json")
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument(
        "--eval-epochs",
        type=int,
        default=10,
        help="epochs per candidate (short, for ranking)",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=8,
        help="candidates per generation (small = feasible)",
    )
    parser.add_argument("--iterations", type=int, default=10, help="FHEO iterations")
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="augment candidates' training images, as train.py does; keep "
        "the same setting as the final run",
    )
    parser.add_argument(
        "--final-epochs",
        type=int,
        default=50,
        help="epochs of the final head run (train.py --epochs); candidates "
        "use the first --eval-epochs of that cosine schedule",
    )
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.relational_head import HeadConfig

    args = parse_args()
    base_cfg = HeadConfig(image_size=args.image_size)
    fheo_cfg = FHEOConfig(
        population=args.population, iterations=args.iterations, seed=args.seed
    )

    result = tune_relational_head(
        fold_dir=Path(args.fold_dir),
        weights=Path(args.weights),
        base_cfg=base_cfg,
        device=args.device,
        eval_epochs=args.eval_epochs,
        cfg=fheo_cfg,
        final_epochs=args.final_epochs,
        augment=args.augment,
        # Written after every candidate; a rerun with the same settings
        # resumes from it.
        state_path=Path(args.output).parent / "fheo_state.json",
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "best_params": result.best_params,
                "best_fitness": result.best_fitness,
                # The fold these were tuned on (its train and val subsets);
                # train.py refuses to use them for any other fold.
                "fold": Path(args.fold_dir).name,
                "final_epochs": args.final_epochs,
                "eval_epochs": args.eval_epochs,
                "augment": args.augment,
                "history": result.history,
            },
            indent=2,
        )
    )

    print("best hyperparameters found")
    for k, v in result.best_params.items():
        print(f" {k}: {v}")
    print(f"best validation Dice: {result.best_fitness:.4f}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
