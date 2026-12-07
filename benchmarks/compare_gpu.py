"""Compare batched GPU scoring with each official ESA case evaluator."""

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.cases import CASE_ORDER, make_reference_problem
from src.evaluation.gpu import gpu_fitness_batch


if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

print("GPU:", torch.cuda.get_device_name(0))
rng = np.random.default_rng(42)
all_match = True

for case_id in CASE_ORDER:
    udp = make_reference_problem(case_id)
    lower, upper = udp.get_bounds()
    candidates = rng.uniform(
        lower,
        upper,
        size=(32, len(lower)),
    )

    # The official ESA UDP is the source of truth for each case.
    cpu_results = np.asarray(
        [udp.fitness(candidate.tolist())[0] for candidate in candidates],
        dtype=np.float64,
    )
    gpu_results = gpu_fitness_batch(candidates, udp).detach().cpu().numpy()
    differences = np.abs(cpu_results - gpu_results)
    matches = np.allclose(cpu_results, gpu_results, rtol=1e-8, atol=1e-10)
    all_match = all_match and matches

    print(
        f"{case_id}: candidates={len(candidates)}, "
        f"max_abs_diff={differences.max():.3g}, "
        f"mean_abs_diff={differences.mean():.3g}, all_match={matches}"
    )

if not all_match:
    raise SystemExit("GPU scoring differs from an official ESA evaluator.")
