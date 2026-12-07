# ESA SpOC-3 Interferometric Mission Optimisation

This project develops and compares search algorithms for the European Space Agency's SpOC-3 Interferometric Mission challenge. It searches for satellite formations with high interferometric coverage and checks candidate submissions with the evaluator provided for each challenge case.

## 1. What is the problem?

For each case, the task is to choose position and velocity offsets for a set of satellites. The ESA evaluator propagates the formation to three observation times, projects the satellite positions onto the XY, XZ, and YZ planes, and scores the autocorrelation fill of those projections.

The decision vector contains six blocks: `dx`, `dy`, `dz`, `dvx`, `dvy`, and `dvz`, with one value per satellite. Position offsets are bounded by `[-1, 1]`; velocity offsets are bounded by `[-10, 10]`.

The evaluator combines the three projection scores at each observation time and uses the weakest observation:

```text
fitness = -min over observation times (Fxy + Fxz + Fyz)
```

The search **minimises** this fitness, so a more negative score is better. In this README, “time” means the challenge's objective score, not how long the program takes to run.

| Case | Satellites | Grid | Problem | ESA evaluator file |
|---|---:|---:|---|---|
| Easy | 5 | 11 × 11 × 11 | `tiny-observatory-in-dro` | [`reference/spoc-3-interferometric-mission-tiny-observatory-in-dro-1711466574922.py`](reference/spoc-3-interferometric-mission-tiny-observatory-in-dro-1711466574922.py) |
| Medium | 40 | 21 × 21 × 21 | `large-observatory-in-dro` | [`reference/spoc-3-interferometric-mission-large-observatory-in-dro-1711466585914.py`](reference/spoc-3-interferometric-mission-large-observatory-in-dro-1711466585914.py) |
| Hard | 40 | 21 × 21 × 21 | `large-observatory-in-halo` | [`reference/esa_reference.py`](reference/esa_reference.py) |

The challenge overview is on the [ESA SpOC-3 challenge page](https://optimise.esa.int/challenge/spoc-3-interferometric-mission/About).

## 2. Best times found

These are the best saved scores in this project, reevaluated on **7 December 2026** with the matching ESA CPU evaluator. The JSON submission vectors match their saved `.npz` checkpoint vectors, and the scores match as well.

| Case | Best score found | Current status |
|---|---:|---|
| Easy | **-0.142857142857** | Best saved candidate|
| Medium | **-1.91017251636** | Best saved candidate|
| Hard | **-1.60797144557** | Best saved candidate|

## 3. Algorithms used

The project contains several search approaches. `main.py` can run a selected algorithm or use `auto`, which cycles through a case-specific list of algorithms. The default choices are coordinate search for easy, Differential Evolution for medium, and incumbent trajectory sweep for hard. The algorithms below have been run or are used in the current search code.

| Algorithm | How it searches |
|---|---|
| **Differential Evolution (`de`)** | Maintains a population of candidate formations. It combines differences between population members to create new candidates, then keeps candidates with better scores. This gives broad exploration of the continuous decision vector. |
| **Genetic search (`genetic`, `balanced-genetic`)** | Selects candidate formations and creates new ones through mutation and recombination. The balanced variant adds mechanisms intended to preserve diversity in the population. |
| **Coordinate search (`coordinate-search`)** | Makes local changes to selected decision variables, keeping a change when it improves the score. It is a direct way to refine an existing candidate. |
| **Grid and multi-satellite search (`satellite-grid-sweep`, `multisat-grid`, `satellite-state-search`)** | Tries discrete grid positions or coordinated changes to one or more satellites, which can find improvements that single-variable continuous moves miss. |
| **LP grid search (`lp-grid`)** | Builds a restricted set of candidate satellite states and uses a linear-programming formulation to select promising combinations, followed by evaluator checks. |
| **Incumbent trajectory sweep (`incumbent-trajectory-sweep`)** | Starts from the best saved formation and tries replacing one, two, three, or four satellite trajectories. An improvement returns the search to smaller changes around the new incumbent. This is the current hard-case default. |
| **Trajectory-pair search (`trajectory-pair-search`)** | Tests coordinated pairs of satellite trajectories as a focused neighborhood search. |
| **Constructive greedy (`constructive-greedy`)** | Builds formations by adding trajectories with high marginal coverage, keeps several partial formations in a beam, and uses randomized destroy-and-repair steps to explore alternatives. This is the recent medium-case search implementation. |
| **Satellite block annealing (`benchmarks/run_satellite_block_anneal.py`)** | Makes a batch of candidates by replacing a block of satellite states, from a few satellites up to the whole formation. Most replacements perturb the current states at different scales; some sample new bounded states. It takes the strongest trial, accepts improvements, and sometimes accepts a worse trial with a temperature-based probability so it can move out of a local optimum. It cools after an improvement and reheats after repeated unproductive iterations. Promising candidates are checked by the official CPU evaluator before being saved. This is a standalone CUDA experiment; it is not currently an option in `main.py --algorithm`. |
| **Heuristic and basin search (`heuristic`, `cell-basin`)** | Applies problem-specific candidate rules or perturbs a candidate to explore nearby regions when local improvement stalls. |
| **Adaptive large-neighborhood search (`alns`, `autonomous-hybrid`)** | Removes a group of satellites and rebuilds it using alternative trajectories. The hybrid version can accept some worse intermediate candidates to help escape local optima. |

The search code also contains experimental variants. A method being available does not mean it has produced the best result; the score changes recorded below show which runs actually saved an improvement.

## 4. Which algorithms improved the score?

The table gives examples of individual runs where the log records that the run improved and saved the best score. Each “from” value is the incumbent score at the start of that run; “to” is the best score recorded by its end. Scores are rounded here for readability. These are run-level improvements, not a controlled comparison of algorithm quality.

| Case | Algorithm | Score before → after | Recorded outcome |
|---|---|---:|---|
| Medium | Differential Evolution | -1.908983 → **-1.910173** | Saved a new project best. |
| Medium | Genetic search | -1.829268 → **-1.856633** | Saved a new project best in that run. |
| Hard | Differential Evolution | -1.410470 → **-1.411660** | Saved a new project best in that run. |
| Hard | Coordinate search | -1.411660 → **-1.424747** | Refined the incumbent and saved the improvement. |
| Hard | Historical `block-anneal` run | -1.506841 → **-1.509221** | A 5,000,000-evaluation run saved a better candidate; the launcher then CPU-checks candidates before updating the submission. This earlier run predates the standalone script described above, so it demonstrates that the earlier block-annealing variant improved the score, not that the current standalone script reproduced that result. It was later surpassed. ([run log](results/logs/hard_block-anneal_segment0010_20261122_205815_337079.log)) |
| Hard | Incumbent trajectory sweep | -1.605592 → **-1.607971** | Saved the current hard best; the log marks the improvement CPU-verified. |

The strongest recent hard improvement came from changing two satellite trajectories together. The sweep log records the score improving first to `-1.606782`, then to `-1.607971`, with both steps marked CPU-verified. This is a concrete example of why coordinated moves can help after single-satellite local search has plateaued.

### Reproducibility and files

Each case's evaluation-ready submission is stored in `results/submissions/` as `<case>_min_submission.json`. The saved best vector and score are stored in `results/cases/<case>_min_best.npz`. Per-run logs in `results/logs/` record the algorithm, starting incumbent, progress, and whether the run saved an improvement.

The case-to-evaluator mapping is defined in [`src/evaluation/cases.py`](src/evaluation/cases.py). The main search launcher is [`main.py`](main.py). The saved JSON submissions were reevaluated with their case-specific CPU evaluators; syntax compilation of `main.py` and the current constructive search file passed. Unit-test suites were not run for this README update.

The most recent medium search stopped before using its full evaluation budget and did not improve the saved score. No optimizer is currently running. The official evaluator files in `reference/` were not modified during this work.
