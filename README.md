# ESA SpOC-3 Interferometric Mission Optimizer

A CUDA-accelerated Python search system for ESA's SpOC-3 Interferometric Mission challenge. The project optimizes independent satellite formations for three official cases, verifies candidates against the supplied Heyoka CPU evaluators, and writes ESA submission JSON files.

> **Current status:** the latest saved hard candidate is `-1.5532421177870315`, verified against the official Heyoka CPU evaluator after LP-guided grid search. Medium remains at `-1.904223676383105`.

## Cases

| Case | ESA problem | Orbit | Satellites | Grid | Saved fitness |
|---|---|---|---:|---:|---:|
| Easy | `tiny-observatory-in-dro` | DRO | 5 | 11³ | `-0.142857142857` |
| Medium | `large-observatory-in-dro` | DRO | 40 | 21³ | `-1.904223676383105` |
| Hard | `large-observatory-in-halo` | HALO | 40 | 21³ | `-1.5532421177870315` |

Fitness values come from the repository's candidate archives and ESA reference evaluators. Treat them as the current search incumbent, not a benchmark leaderboard.

## How the optimizer works

### Decision vector

Each candidate is a flat float64 vector containing six blocks:

```text
[dx satellites, dy satellites, dz satellites,
 dvx satellites, dvy satellites, dvz satellites]
```

- Position inputs: `[-1, 1]`
- Velocity inputs: `[-10, 10]`, with a configurable search velocity bound
- Easy: 30 decision variables
- Medium/hard: 240 decision variables

### Evaluation

[`src/evaluation/cases.py`](src/evaluation/cases.py) loads the exact ESA reference problem for each case. It validates `heyoka==3.2.0` and rejects mismatches between the supplied evaluator and the repository's case metadata.

[`src/evaluation/gpu.py`](src/evaluation/gpu.py) evaluates a batch of formations in PyTorch/CUDA:

1. Propagates candidate satellite perturbations through the precomputed state-transition matrices.
2. Converts positions to 3-D grid indices at the three observation times.
3. Builds occupied volume grids.
4. Projects the volume onto XY, XZ, and YZ planes.
5. Measures the autocorrelation fill factor of each projection.
6. Returns the negative sum of plane fill factors at the weakest observation.

[`src/evaluation/constraints.py`](src/evaluation/constraints.py) rescales candidates to keep every propagated position strictly inside the observation bounds.

### Search algorithms

| Algorithm | Use |
|---|---|
| `de` | Whole-satellite differential evolution with elite p-best guidance; archived basins seed both initialization and stagnation refreshes. |
| `genetic` | Rank selection with satellite crossover, archive-seeded basin neighborhoods at initialization and refreshes, and broader mutations. |
| `hybrid` | One GPU-batched search combining full-covariance CMA-ES proposals with heavy-tailed annealing visits and temperature-based population acceptance. |
| `heuristic` | Coverage-guided mutations using the weakest observation and satellite-specific grid guidance. |
| `lp-grid` | Coverage-ranked grid best response; a GLOP linear program finds feasible states for target cells. |
| `coordinate-search` | Directly explores grid-boundary transitions and selected-satellite changes. |
| `multisat-grid` | Experimental discrete search combining projected-difference-guided 3D cells with multi-satellite moves. |
| `auto` | Cycles through all seven algorithms, including LP-grid and multi-satellite grid search. |

The official score is discrete. All population methods additionally rank by the sum of observation scores when the weakest-observation fitness ties, but this secondary score never replaces CPU fitness in saved candidates.

`hybrid` is one search, not alternating standalone algorithms: CMA-ES generates covariance-guided candidates, annealing applies heavy-tailed block visits to a subset, and temperature-based acceptance updates the shared population. The resulting candidates also train CMA-ES's covariance.

`lp-grid` runs one search segment when selected directly; in `auto`, it runs
once per cycle before moving to the next algorithm. Both grid algorithms are
also independently selectable. LP-grid uses the official ESA state-transition
matrices and discrete score, and only promotes candidates after official
Heyoka CPU verification. Since `auto` now includes LP-grid, install its optional
solver before starting:

```powershell
& $python -m pip install -r requirements-lp.txt
& $python -u main.py --hard --algorithm lp-grid --lp-limit 50000
```

## Quick start

Create or activate the documented ESA environment, then run from the repository root:

```powershell
$python = 'C:\Users\User\miniforge3\envs\esa_official_311\python.exe'
& $python -u main.py --hard
```

The continuous launcher defaults to the case-specific algorithm:

```powershell
& $python -u main.py --easy
& $python -u main.py --medium
& $python -u main.py --hard
```

Select an algorithm explicitly:

```powershell
& $python -u main.py --hard --algorithm genetic
& $python -u main.py --hard --algorithm de
& $python -u main.py --hard --algorithm coordinate-search
& $python -u main.py --hard --algorithm hybrid
& $python -u main.py --hard --algorithm heuristic
& $python -u main.py --medium --algorithm multisat-grid --iterations 100000
& $python -u main.py --hard --algorithm lp-grid --lp-limit 50000 --lp-improvements 1
```

`main.py` writes each completed segment to `results/logs/`, then updates a submission only after CPU verification. Press Ctrl+C to stop a continuous run.

## Direct fixed-budget runs

For experiments and fair algorithm comparisons, invoke the population runner directly. A fixed run retains only that algorithm's population and random state for the full budget.

```powershell
& $python -u -m benchmarks.run_optimization `
  --case hard `
  --algorithm de `
  --iterations 10000000 `
  --population-size 4096 `
  --batch-size 2048 `
  --restart-after 100 `
  --seed 239817
```

Genetic search:

```powershell
& $python -u -m benchmarks.run_optimization `
  --case hard `
  --algorithm genetic `
  --iterations 20000000 `
  --population-size 1024 `
  --batch-size 2048 `
  --restart-after 50 `
  --temperature 0.35 `
  --seed 239820
```

Run coordinate search directly:

```powershell
& $python -u -m benchmarks.run_coordinate_search `
  --case hard `
  --evaluations 10000000 `
  --batch-size 2048 `
  --seed 777
```

The experimental discrete multi-satellite search targets 3D grid cells by
their combined projected-difference gain, then scores unique configurations
in GPU batches. Each result is checked with the official CPU evaluator and
saved separately under `results/experiments/`. It checkpoints each new best
and verifies/saves the best-so-far candidate on Ctrl+C. Run it through
`main.py` to promote a strictly better verified candidate automatically; use
the standalone runner when you need to choose a custom initial candidate:

```powershell
& $python -u -m benchmarks.run_grid_pair_search `
  --case hard `
  --evaluations 100000 `
  --batch-size 2048 `
  --seed 239821 `
  --promote
```

The standalone random-search tool is also available:

```powershell
& $python -u -m benchmarks.run_random_search --case hard --evaluations 10000000
```

Use a fresh seed and a separate checkpoint path for each independent experiment. The saved RNG state is not a population checkpoint; only the incumbent candidate and RNG stream are restored.

## Search budgets and behavior

The default budgets are implemented in [`main.py`](main.py):

- `auto`: 5 million evaluations per standard algorithm segment; LP-grid uses
  50,000 LP calls and multisat-grid uses 100,000 evaluations by default.
- Explicit coordinate search: 10 million evaluations unless `--iterations` is supplied.
- Multisat-grid: 100,000 evaluations unless `--iterations` is supplied.
- LP-grid: 50,000 LP calls unless `--lp-limit` or `--iterations` is supplied.

`--iterations` overrides the segment budget for every algorithm; for LP-grid,
it counts LP solver calls rather than candidate fitness evaluations.
- Explicit hard DE: 10 million evaluations unless `--iterations` is supplied.
- Other explicit population searches: 2 million evaluations unless `--iterations` is supplied.

Hybrid CMA progress is printed about every 5,000 evaluations; this changes
terminal update frequency only, not the search budget or population.

Useful `main.py` options:

```text
--iterations N       Override the per-segment budget
--batch-size N       GPU batch size
--population-size N  Population size
--seed N             Base seed or fixed population seed
--restart-after N    Stagnation generations before refresh/restart
--temperature F      Genetic parent-selection temperature
--velocity-bound F   Search-space velocity bound
--target-score F     Stop the cutoff after this best score is reached
--resume-rng PATH    Resume a population RNG checkpoint
--rng-jump N         Advance the RNG stream
--lp-limit N         LP calls for the one-shot lp-grid search
--lp-improvements N  Accepted improvements for lp-grid
--lp-epsilon F       Interior margin for lp-grid feasibility constraints
```

`--target-score` is not a termination flag. Once the target is reached, it removes the score cutoff and the continuous run continues.

## Practical experiment strategy

The saved values show repeated hard/medium searches, but many log segments finish without improvement:

- Keep hard DE or genetic runs long enough to test an entire population basin.
- Change seeds for basin diversity; repeating the incumbent/RNG checkpoint may repeat the same plateau.
- Use genetic or DE for broad search, coordinate search for grid-boundary refinement, and the hybrid for covariance-guided exploration with annealed basin escapes.
- Compare results at equal evaluation budgets and seeds, not just total wall-clock time.
- One GPU search should be the default on the RTX 5070 Laptop GPU because search processes contend for the same device memory and may reduce throughput.

## Verification and submission

CPU-verify every saved candidate and regenerate the three submission JSON files:

```powershell
& $python -m benchmarks.build_submission
```

`build_submission.py`:

- Loads the official UDP for each case.
- Checks candidate shape and ESA input bounds.
- Checks all observation-space feasibility constraints.
- Evaluates the candidate on the CPU reference implementation.
- Confirms it matches the saved GPU fitness.
- Writes `results/submissions/<case>_min_submission.json`.

This command does not upload candidates to ESA.

## Saved artifacts

| Path | Purpose |
|---|---|
| `results/cases/<case>_min_best.npz` | Current best candidate, fitness, and run metadata. |
| `results/cases/<case>_optimizer_rng.npz` | Population RNG checkpoint. |
| `results/cases/<case>_boundary_checkpoint.npz` | Coordinate-search incumbent and stagnation state. |
| `results/cases/<case>_coordinate_checkpoint.npz` | Coordinate-search auxiliary state. |
| `results/cases/<case>_random_checkpoint.npz` | Random-search state. |
| `results/submissions/<case>_min_submission.json` | ESA submission payload. |
| `results/logs/*.log` | Search stdout, progress, interruptions, and final summaries. |

Candidate improvements are protected by file locks in `save_candidate_progress()`. Interrupted runs preserve completed candidate improvements, while an unfinished segment may not have a newly saved RNG checkpoint.

## Tests and GPU diagnostics

Focused unit tests:

```powershell
& $python -m unittest `
  benchmarks.test_population_algorithms `
  benchmarks.test_cma_es `
  benchmarks.test_coverage_heuristic `
  benchmarks.test_main_algorithm_selection `
  benchmarks.test_coordinate_search_restart `
  benchmarks.test_candidate_save
```

Additional GPU diagnostics:

```powershell
& $python benchmarks.compare_gpu
& $python benchmarks.benchmark_batch
& $python benchmarks.test_autocorrelation
& $python benchmarks.test_pygmo_gpu
```

## Repository layout

```text
main.py                         Continuous case and algorithm launcher
benchmarks/
  run_optimization.py           CUDA population search runner
  run_coordinate_search.py      Grid-boundary coordinate search
  run_grid_pair_search.py       Discrete multi-satellite search experiment
  run_random_search.py          Independent random search
  discrete_local_search.py      Exact grid-difference scoring and moves
  coverage_heuristic.py         Coverage-guided heuristic
  cma_es.py                     Full-covariance CMA-ES
  build_submission.py           CPU verification and ESA JSON generation
  test_*.py                     Unit, algorithm, and launcher tests
src/evaluation/
  cases.py                      ESA case metadata and reference loading
  gpu.py                        Batched PyTorch/CUDA evaluator
  constraints.py                Observation-bound enforcement
  objectives.py                 CPU observation scores
reference/                      Supplied ESA/Heyoka reference evaluators
results/cases/                  Saved candidates and optimizer checkpoints
results/submissions/            ESA-ready JSON submissions
results/logs/                   Segment logs and experiment history
```

## Environment

- Python 3.11 (documented environment: `esa_official_311`)
- NumPy
- CUDA-enabled PyTorch
- `heyoka==3.2.0`
- CUDA-capable NVIDIA GPU

The existing test environment is an NVIDIA GeForce RTX 5070 Laptop GPU.
