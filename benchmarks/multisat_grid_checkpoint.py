"""Atomic, versioned checkpoints for the standalone multi-satellite grid search."""

import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np


class CheckpointError(ValueError):
    pass


def _read_checkpoint(path):
    with np.load(path, allow_pickle=False) as saved:
        if "metadata" not in saved.files:
            raise CheckpointError(f"Checkpoint has no metadata: {path}")
        metadata = json.loads(str(saved["metadata"].item()))
        arrays = {
            key: np.asarray(saved[key]).copy()
            for key in saved.files
            if key != "metadata"
        }
    if metadata.get("format_version") != 1:
        raise CheckpointError(f"Unsupported checkpoint format: {path}")
    return arrays, metadata


def load_latest_checkpoint(path, previous_path):
    """Load the newest valid checkpoint without altering either file."""
    path = Path(path)
    previous_path = Path(previous_path)
    errors = []
    for candidate in (path, previous_path):
        if not candidate.is_file():
            continue
        try:
            arrays, metadata = _read_checkpoint(candidate)
            return arrays, metadata, candidate, errors
        except (
            OSError,
            ValueError,
            KeyError,
            zipfile.BadZipFile,
            EOFError,
        ) as error:
            errors.append(f"{candidate}: {error}")
    if errors:
        raise CheckpointError(
            "No valid multi-satellite grid checkpoint was found: "
            + "; ".join(errors)
        )
    return None


def _durable_copy(source, destination):
    temporary = destination.with_name(
        f"{destination.name}.{os.getpid()}.tmp"
    )
    try:
        with source.open("rb") as input_file, temporary.open("wb") as output_file:
            shutil.copyfileobj(input_file, output_file)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_save_checkpoint(path, previous_path, arrays, metadata):
    """Durably write a checkpoint, retaining the prior valid generation."""
    path = Path(path)
    previous_path = Path(previous_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    try:
        with temporary.open("wb") as checkpoint_file:
            np.savez_compressed(
                checkpoint_file,
                metadata=np.asarray(
                    json.dumps(metadata, sort_keys=True, separators=(",", ":"))
                ),
                **arrays,
            )
            checkpoint_file.flush()
            os.fsync(checkpoint_file.fileno())

        _read_checkpoint(temporary)
        if path.is_file():
            try:
                _read_checkpoint(path)
            except (
                OSError,
                ValueError,
                KeyError,
                zipfile.BadZipFile,
                EOFError,
            ):
                pass
            else:
                _durable_copy(path, previous_path)
        os.replace(temporary, path)
        if os.name != "nt":
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()
