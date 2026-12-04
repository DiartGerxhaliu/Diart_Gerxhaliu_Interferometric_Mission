# ESA SpOC-3 Interferometric Mission Optimizer

A CUDA-accelerated Python search system for ESA's SpOC-3 Interferometric Mission challenge. The project optimizes independent satellite formations for three official cases, verifies candidates against the supplied Heyoka CPU evaluators, and writes ESA submission JSON files.

> **Current status:** the saved hard candidate is `-1.5591909577632364` and medium is `-1.9101725163593102`. Run the official verifier before submission.

## Cases

| Case | ESA problem | Orbit | Satellites | Grid | Saved fitness |
|---|---|---|---:|---:|---:|
| Easy | `tiny-observatory-in-dro` | DRO | 5 | 11³ | `-0.142857142857` |
| Medium | `large-observatory-in-dro` | DRO | 40 | 21³ | `-1.9101725163593102` |
| Hard | `large-observatory-in-halo` | HALO | 40 | 21³ | `-1.5591909577632364` |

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
| `hybrid` | Shares a population between full CMA-ES batches and heavy-tailed annealing batches; only unmodified CMA samples update covariance. |
| `heuristic` | Coverage-guided mutations using the weakest observation and satellite-specific grid guidance. |
| `lp-grid` | Coverage-ranked grid best response; a GLOP linear program finds feasible states for target cells. |
| `coordinate-search` | Directly explores grid-boundary transitions and selected-satellite changes. |
| `multisat-grid` | Objective-ranked discrete search over all satellites with LP-feasible cell moves and bounded, diverse multi-satellite beam layers. |
| `alns` | Adaptive destroy-and-repair over coordinated satellite neighborhoods, with GPU-scored complete formations and simulated-annealing acceptance. |
| `fcmaes-bite` | BiteOpt bounded global search, restarted from the shared best at every launcher segment and scored with the official CPU evaluator. |
| `auto` | Cycles through the configured case algorithms; the hard cycle includes `fcmaes-bite`. |

The official score is discrete. All population methods additionally rank by the sum of observation scores when the weakest-observation fitness ties, but this secondary score never replaces CPU fitness in saved candidates.

`hybrid` remains available for manual runs with a shared population, but is
excluded from automatic rotation. An evaluation-credit schedule allocates
whole batches to CMA-ES or dual annealing at the existing temperature-dependent
annealing share. CMA covariance is updated only from CMA-generated candidates,
preventing annealed visits from corrupting its direction/fitness feedback. The
operators still compete through the same population and objective. Ineffective
CMA restarts increase their wait interval (up to eight times the configured
interval) and exploration scale; productive restarts shorten the interval and
reduce the scale.

DE and genetic search report normalized population diversity and expand the
recovery fraction when spread collapses. Unproductive recoveries wait longer
before repeating; progress shortens that interval. Recovery replaces only part
of the population and keeps the incumbent pinned, so it does not discard the
current population or global best.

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

The hard auto cycle also uses the optional fcmaes BiteOpt search. Install its
dependency with `python -m pip install -r requirements-fcmaes.txt`, or select it
directly:

```powershell
& $python -u main.py --hard --algorithm fcmaes-bite --iterations 5000000 --target-score -1.6
```

Each BiteOpt segment reloads `results/cases/hard_min_best.npz`; verified
improvements are written atomically to that shared checkpoint and the hard
submission JSON is refreshed by `main.py` after the segment completes.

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
& $python -u main.py --hard --shared-archive
& $python -u main.py --medium --algorithm multisat-grid --iterations 100000
& $python -u main.py --hard --algorithm multisat-grid --multisat-beam-width 16 --multisat-candidate-limit 6 --multisat-max-move-arity 3
& $python -u main.py --hard --algorithm lp-grid --lp-limit 50000 --lp-improvements 1
& $python -u main.py --hard --algorithm alns --iterations 100000 --seed 239817
```

`main.py` writes each completed segment to `results/logs/`, then updates a submission only after CPU verification. Press Ctrl+C to stop a continuous run.

ALNS is deliberately excluded from automatic rotation and runs once when
selected. It is also independently runnable; the default temperature is
calibrated from the median positive fitness delta in the first batch to target
35% acceptance for a representative worsening move. Stagnation reheats target
65% acceptance for that same observed delta, providing a data-derived maximum
temperature. Reheating occurs only when a global-stagnation stage is crossed;
elite diversification does not reset temperature. Progress logs report both
temperature bounds and observed worsening-move acceptance statistics:

```powershell
& $python -u -m benchmarks.run_alns --case hard --evaluations 100000 --seed 239817
```

Each run saves an atomic checkpoint and detailed statistics alongside its
experiment result. Resume an interrupted run with the checkpoint path printed
by the runner; its saved RNG, current formation, global best, cache, archive,
adaptive operator weights, temperature, and remaining budget are restored:

```powershell
& $python -u -m benchmarks.run_alns --resume results/experiments/<run>.checkpoint.npz
```

The evaluation budget and adaptive parameters remain those in the checkpoint
unless a larger total budget is explicitly supplied with `--evaluations`.

Multisat-grid retains multiple geometry- and coverage-guided moves per
satellite, adds LP-feasible alternatives while protecting the satellite's
other observation cells, and evaluates coordinated pairs and deeper beam
layers even when a single move improves fitness. Configure its search with
`--multisat-beam-width`, `--multisat-candidate-limit`,
`--multisat-compound-limit`, `--multisat-max-move-arity`, and
`--multisat-lp-candidates-per-satellite`. Defaults keep the segment evaluation
budget unchanged.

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

The base budgets are implemented in [`main.py`](main.py):

- `auto`: standard methods start at 5 million evaluations; LP-grid starts at
  50,000 solver calls and multisat-grid at 100,000 evaluations. Auto adapts each
  algorithm's next block from completed results: stagnation preserves at least
  the base budget, while an improvement can raise it by 25% or 50%. Budgets are
  bounded between base and 2x base. On first use, the controller bootstraps
  from up to four recent completed logs and persists metrics, full-cycle
  stagnation, and recovery history in
  `results/cases/<case>_auto_budget_state.json`.
- Explicit coordinate search: 10 million evaluations unless `--iterations` is supplied.
- Multisat-grid: 100,000 evaluations unless `--iterations` is supplied.
- LP-grid: 50,000 LP calls unless `--lp-limit` or `--iterations` is supplied.

`--iterations` overrides the segment budget for every algorithm and disables
auto adaptation; for LP-grid, it counts LP solver calls rather than candidate
fitness evaluations. Use `--fixed-auto-budgets` to keep auto at its base limits.
Auto global-stagnation tracking and recovery remain active with fixed budgets.
After three stagnant complete cycles (all six automatic algorithms), recovery
diversification escalates through wide, basin-focused, and satellite-focused
strategies. The interval is configurable with `--recovery-stage-cycles`; global
improvements reset recovery intensity. The cycle and recovery history survive
restarts. Legacy scheduler entries for `hybrid` are ignored for rotation while
their saved per-algorithm budget history is retained.
- Explicit hard DE: 10 million evaluations unless `--iterations` is supplied.
- Other explicit population searches: 2 million evaluations unless `--iterations` is supplied.

Hybrid progress reports operator, diversity, stagnation, improvement count,
throughput, and CMA restart effectiveness about every 5,000 evaluations.
Auto logs also record score gain, completed evaluations/calls, elapsed time,
and seconds per evaluation.

Useful `main.py` options:

```text
--iterations N       Override the per-segment budget
--fixed-auto-budgets Keep auto at the default segment budgets
--recovery-stage-cycles N  Stagnant full auto cycles per recovery stage (default 3)
--shared-archive     Share diverse elites across population-search segments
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

`--shared-archive` opts population algorithms into a separate per-case elite
archive. It merges up to 64 current population candidates per segment, retains
at most 12 quality-ranked but distinct basins, and inserts only a small subset
into later populations; it does not replace an algorithm's population. It is
disabled by default and does not change the official best candidate.

## Practical experiment strategy

Historical hard/medium logs show that several methods plateau for repeated
full blocks. Auto preserves each method's base budget during stagnation and
escalates diversification only after complete seven-algorithm cycles without a
new global best. Use `--fixed-auto-budgets` for controlled fixed-allocation runs.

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
