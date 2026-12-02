"""Persist per-algorithm auto budgets using observed search productivity."""

import json
import math
from pathlib import Path


MINIMUM_BUDGET_FRACTION = 0.1
MAXIMUM_BUDGET_MULTIPLE = 2.0
HISTORY_LIMIT = 12


def _bounded_budget(value, base_budget):
    minimum = max(1, math.ceil(base_budget * MINIMUM_BUDGET_FRACTION))
    maximum = max(minimum, math.floor(base_budget * MAXIMUM_BUDGET_MULTIPLE))
    return min(maximum, max(minimum, int(value)))


def next_budget(
    base_budget,
    current_budget,
    improved,
    *,
    evaluated_fraction=1.0,
    better_efficiency=True,
):
    """Reward an improving segment; halve an unproductive block, within bounds."""
    if base_budget <= 0 or current_budget <= 0:
        raise ValueError("Budgets must be positive.")
    if not 0 <= evaluated_fraction <= 1:
        raise ValueError("Evaluated fraction must be in [0, 1].")
    if improved:
        factor = 1.5 if better_efficiency else 1.25
    else:
        factor = 0.5 * max(0.2, min(1.0, evaluated_fraction * 2.0))
    value = round(current_budget * factor)
    if improved:
        value = max(base_budget, value)
    return _bounded_budget(value, base_budget)


def completed_log_outcomes(log_dir, case_id, algorithm, limit=4):
    """Return recent completed segment outcomes, ignoring interrupted logs."""
    pattern = f"{case_id}_{algorithm}_segment*.log"
    completed = []
    for path in sorted(
        Path(log_dir).glob(pattern),
        key=lambda item: item.stat().st_mtime,
    ):
        text = path.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("Improved saved best this run: "):
                completed.append(line.rsplit(" ", 1)[-1] == "yes")
                break
    return completed[-limit:]


def load_state(path, case_id, log_dir, base_budgets):
    """Load prior auto state, or bootstrap budget levels from completed logs."""
    path = Path(path)
    if path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("version") != 1 or state.get("case") != case_id:
            raise ValueError(f"Auto budget state does not match case {case_id!r}: {path}")
        if not isinstance(state.get("algorithms"), dict):
            raise ValueError(f"Auto budget state is malformed: {path}")
        return state

    algorithms = {}
    for algorithm, base_budget in base_budgets.items():
        budget = base_budget
        streak = 0
        history = completed_log_outcomes(log_dir, case_id, algorithm)
        for improved in history:
            budget = next_budget(base_budget, budget, improved)
            streak = 0 if improved else streak + 1
        algorithms[algorithm] = {
            "next_budget": budget,
            "consecutive_stagnant": streak,
            "history": [],
        }
    return {"version": 1, "case": case_id, "algorithms": algorithms}


def recommended_budget(state, algorithm, base_budget):
    entry = state["algorithms"].get(algorithm)
    if entry is None:
        return base_budget
    return _bounded_budget(entry["next_budget"], base_budget)


def record_segment(
    state,
    algorithm,
    *,
    base_budget,
    budget,
    improved,
    score_before,
    score_after,
    evaluations,
    elapsed_seconds,
):
    if (
        evaluations < 0
        or not math.isfinite(elapsed_seconds)
        or elapsed_seconds < 0
        or not math.isfinite(score_before)
        or not math.isfinite(score_after)
    ):
        raise ValueError("Evaluation count and elapsed time must be non-negative.")
    entry = state["algorithms"].setdefault(
        algorithm,
        {"next_budget": base_budget, "consecutive_stagnant": 0, "history": []},
    )
    evaluated_fraction = min(1.0, evaluations / max(1, budget))
    seconds_per_evaluation = (
        float(elapsed_seconds) / evaluations if evaluations else None
    )
    score_gain = max(0.0, float(score_before) - float(score_after))
    score_gain_per_second = (
        score_gain / elapsed_seconds if elapsed_seconds > 0 else None
    )
    prior_rates = [
        run["score_gain_per_second"]
        for run in entry.get("history", [])
        if run.get("improved") and run.get("score_gain_per_second") is not None
    ]
    better_efficiency = (
        not prior_rates
        or (
            score_gain_per_second is not None
            and score_gain_per_second
            >= sorted(prior_rates)[len(prior_rates) // 2]
        )
    )
    next_value = next_budget(
        base_budget,
        budget,
        improved,
        evaluated_fraction=evaluated_fraction,
        better_efficiency=better_efficiency,
    )
    stagnant = 0 if improved else entry["consecutive_stagnant"] + 1
    run = {
        "budget": int(budget),
        "evaluations": int(evaluations),
        "elapsed_seconds": float(elapsed_seconds),
        "seconds_per_evaluation": (
            seconds_per_evaluation
        ),
        "evaluations_per_second": (
            evaluations / float(elapsed_seconds) if elapsed_seconds > 0 else None
        ),
        "evaluated_fraction": evaluated_fraction,
        "improved": bool(improved),
        "score_before": float(score_before),
        "score_after": float(score_after),
        "score_gain": score_gain,
        "score_gain_per_second": score_gain_per_second,
        "consecutive_stagnant": stagnant,
        "next_budget": next_value,
    }
    history = entry.setdefault("history", [])
    history.append(run)
    del history[:-HISTORY_LIMIT]
    entry["next_budget"] = next_value
    entry["consecutive_stagnant"] = stagnant
    return run


def save_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as output:
            json.dump(state, output, indent=2, sort_keys=True)
            output.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
