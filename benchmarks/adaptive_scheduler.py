"""Persist per-algorithm auto budgets using observed search productivity."""

import json
import math
from pathlib import Path


MINIMUM_BUDGET_FRACTION = 1.0
MAXIMUM_BUDGET_MULTIPLE = 2.0
HISTORY_LIMIT = 12
RECOVERY_HISTORY_LIMIT = 24
RECOVERY_STRATEGIES = ("wide", "basin", "satellite")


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
    """Reward productive segments without shrinking an unproductive search budget."""
    if base_budget <= 0 or current_budget <= 0:
        raise ValueError("Budgets must be positive.")
    if not 0 <= evaluated_fraction <= 1:
        raise ValueError("Evaluated fraction must be in [0, 1].")
    if improved:
        factor = 1.5 if better_efficiency else 1.25
        value = max(base_budget, round(current_budget * factor))
    else:
        value = max(base_budget, current_budget)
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
        state.setdefault("global_cycles", 0)
        state.setdefault("global_stagnant_cycles", 0)
        state.setdefault("recovery_stage", 0)
        state.setdefault("recovery_failure_streak", 0)
        state.setdefault("recovery_history", [])
        state.setdefault(
            "cycle",
            {"completed_algorithms": [], "improved": False},
        )
        cycle = state["cycle"]
        if isinstance(cycle, dict) and isinstance(
            cycle.get("completed_algorithms"), list
        ):
            active_algorithms = set(base_budgets)
            cycle["completed_algorithms"] = [
                algorithm
                for algorithm in cycle["completed_algorithms"]
                if algorithm in active_algorithms
            ]
        for algorithm, base_budget in base_budgets.items():
            entry = state["algorithms"].get(algorithm)
            if entry is not None:
                # Normalize legacy budgets that were already reduced by stagnation.
                entry["next_budget"] = max(
                    base_budget, int(entry.get("next_budget", base_budget))
                )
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
    return {
        "version": 1,
        "case": case_id,
        "algorithms": algorithms,
        "global_cycles": 0,
        "global_stagnant_cycles": 0,
        "recovery_stage": 0,
        "recovery_failure_streak": 0,
        "recovery_history": [],
        "cycle": {"completed_algorithms": [], "improved": False},
    }


def recommended_budget(state, algorithm, base_budget):
    entry = state["algorithms"].get(algorithm)
    if entry is None:
        return base_budget
    return _bounded_budget(max(base_budget, entry["next_budget"]), base_budget)


def recovery_configuration(state, stage_interval):
    """Return an unbounded recovery stage and a strategy that rotates after failures."""
    if stage_interval <= 0:
        raise ValueError("Recovery stage interval must be positive.")
    stage = int(state.get("global_stagnant_cycles", 0)) // stage_interval
    if stage == 0:
        return 0, None
    failures = int(state.get("recovery_failure_streak", 0))
    strategy_index = (stage - 1 + failures) % len(RECOVERY_STRATEGIES)
    return stage, RECOVERY_STRATEGIES[strategy_index]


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
    cycle_algorithms=(),
    recovery_stage_interval=3,
    recovery_stage=0,
    recovery_strategy=None,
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

    cycle_result = None
    if cycle_algorithms:
        if recovery_stage_interval <= 0:
            raise ValueError("Recovery stage interval must be positive.")
        state.setdefault("global_cycles", 0)
        state.setdefault("global_stagnant_cycles", 0)
        state.setdefault("recovery_stage", 0)
        state.setdefault("recovery_failure_streak", 0)
        state.setdefault("recovery_history", [])
        cycle = state.setdefault(
            "cycle", {"completed_algorithms": [], "improved": False}
        )
        completed = set(cycle.get("completed_algorithms", []))
        completed.add(algorithm)
        cycle["completed_algorithms"] = sorted(completed)
        cycle["improved"] = bool(cycle.get("improved", False) or improved)
        cycle["recovery_stage"] = max(
            int(cycle.get("recovery_stage", 0)), int(recovery_stage)
        )
        if recovery_strategy:
            cycle["recovery_strategy"] = recovery_strategy

        required = set(cycle_algorithms)
        if required.issubset(completed):
            global_improved = bool(cycle["improved"])
            state["global_cycles"] = int(state.get("global_cycles", 0)) + 1
            if global_improved:
                state["global_stagnant_cycles"] = 0
                state["recovery_stage"] = 0
                state["recovery_failure_streak"] = 0
            else:
                state["global_stagnant_cycles"] = (
                    int(state.get("global_stagnant_cycles", 0)) + 1
                )
                state["recovery_stage"] = (
                    state["global_stagnant_cycles"] // recovery_stage_interval
                )

            attempted_stage = int(cycle.get("recovery_stage", 0))
            if attempted_stage > 0:
                attempt_succeeded = global_improved
                if attempt_succeeded:
                    state["recovery_failure_streak"] = 0
                else:
                    state["recovery_failure_streak"] = (
                        int(state.get("recovery_failure_streak", 0)) + 1
                    )
                attempts = state.setdefault("recovery_history", [])
                attempts.append(
                    {
                        "cycle": state["global_cycles"],
                        "stage": attempted_stage,
                        "strategy": cycle.get("recovery_strategy"),
                        "improved_global_best": attempt_succeeded,
                    }
                )
                del attempts[:-RECOVERY_HISTORY_LIMIT]

            cycle_result = {
                "completed": True,
                "cycle": state["global_cycles"],
                "improved": global_improved,
                "global_stagnant_cycles": state["global_stagnant_cycles"],
                "recovery_stage": state["recovery_stage"],
            }
            state["cycle"] = {
                "completed_algorithms": [],
                "improved": False,
                "recovery_stage": 0,
            }
        else:
            cycle_result = {
                "completed": False,
                "cycle": int(state.get("global_cycles", 0)) + 1,
                "completed_algorithms": cycle["completed_algorithms"],
            }
    run["global_cycle"] = cycle_result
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
