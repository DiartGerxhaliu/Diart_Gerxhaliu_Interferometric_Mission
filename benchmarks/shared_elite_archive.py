"""Merge population candidates into a bounded, diverse shared elite archive."""

from pathlib import Path

import numpy as np

from benchmarks.diverse_archive import update_diverse_archive


def update_shared_archive(
    path,
    case_id,
    candidates,
    fitnesses,
    secondary_scores,
    lower,
    upper,
    *,
    max_size=12,
    minimum_distance=0.05,
):
    path = Path(path)
    candidates = np.asarray(candidates, dtype=np.float64)
    fitnesses = np.asarray(fitnesses, dtype=np.float64)
    secondary_scores = np.asarray(secondary_scores, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if (
        candidates.ndim != 2
        or candidates.shape[1:] != lower.shape
        or lower.shape != upper.shape
        or fitnesses.shape != (len(candidates),)
        or secondary_scores.shape != fitnesses.shape
        or len(candidates) == 0
        or not np.isfinite(candidates).all()
        or not np.isfinite(fitnesses).all()
        or not np.isfinite(secondary_scores).all()
        or np.any(candidates < lower)
        or np.any(candidates > upper)
    ):
        raise ValueError("Shared archive candidates, scores, or bounds are invalid.")

    archive_x = archive_fitness = archive_secondary = None
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if (
                "case_id" not in saved.files
                or str(saved["case_id"].item()) != case_id
            ):
                raise ValueError(f"Shared archive does not match case {case_id!r}.")
            archive_x = np.asarray(saved["x"], dtype=np.float64)
            archive_fitness = np.asarray(saved["fitness"], dtype=np.float64)
            archive_secondary = np.asarray(
                saved["secondary"], dtype=np.float64
            )
        if (
            archive_x.ndim != 2
            or archive_x.shape[1:] != lower.shape
            or archive_fitness.shape != (len(archive_x),)
            or archive_secondary.shape != archive_fitness.shape
            or not np.isfinite(archive_x).all()
            or not np.isfinite(archive_fitness).all()
            or not np.isfinite(archive_secondary).all()
        ):
            raise ValueError(f"Shared archive contains invalid data: {path}")
        archive_x = np.clip(archive_x, lower, upper)

    order = np.lexsort((-secondary_scores, fitnesses))
    for index in order:
        archive_x, archive_fitness, archive_secondary = update_diverse_archive(
            archive_x,
            archive_fitness,
            archive_secondary,
            candidates[index],
            fitnesses[index],
            secondary_scores[index],
            max_size=max_size,
            minimum_distance=minimum_distance,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.stem + ".tmp.npz")
    try:
        np.savez_compressed(
            temporary_path,
            case_id=case_id,
            archive_version=1,
            coordinate_system="normalized_search_bounds",
            lower_bounds=lower,
            upper_bounds=upper,
            x=archive_x,
            fitness=archive_fitness,
            secondary=archive_secondary,
        )
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return archive_x, archive_fitness, archive_secondary
