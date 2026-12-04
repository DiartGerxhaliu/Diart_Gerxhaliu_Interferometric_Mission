"""Persistent exact-score cache for multi-satellite grid formations."""

import sqlite3
from pathlib import Path

import numpy as np


class GridEvaluationCache:
    def __init__(self, path, observation_count):
        if type(observation_count) is not int or observation_count < 1:
            raise ValueError("Observation count must be a positive integer.")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.observation_count = observation_count
        self.connection = sqlite3.connect(self.path, timeout=30.0)
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.execute("PRAGMA synchronous = FULL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS scored_formations ("
            "signature BLOB PRIMARY KEY, fitness REAL NOT NULL, "
            "observations BLOB NOT NULL) WITHOUT ROWID"
        )
        self.connection.commit()
        self._count = int(
            self.connection.execute(
                "SELECT COUNT(*) FROM scored_formations"
            ).fetchone()[0]
        )

    @property
    def count(self):
        return self._count

    def get_many(self, signatures):
        if not signatures:
            return {}
        found = {}
        for start in range(0, len(signatures), 800):
            batch = signatures[start : start + 800]
            placeholders = ",".join("?" for _ in batch)
            rows = self.connection.execute(
                "SELECT signature, fitness, observations "
                f"FROM scored_formations WHERE signature IN ({placeholders})",
                batch,
            )
            for signature, fitness, observations in rows:
                scores = np.frombuffer(observations, dtype=np.float64)
                if scores.shape != (self.observation_count,):
                    raise ValueError(
                        "Persistent evaluation cache has malformed observations."
                    )
                found[bytes(signature)] = (float(fitness), scores.copy())
        return found

    def put_many(self, entries):
        entries = [
            (
                bytes(signature),
                float(fitness),
                np.asarray(observations, dtype=np.float64).tobytes(),
            )
            for signature, fitness, observations in entries
        ]
        if not entries:
            return 0
        before = self.connection.total_changes
        with self.connection:
            self.connection.executemany(
                "INSERT OR IGNORE INTO scored_formations "
                "(signature, fitness, observations) VALUES (?, ?, ?)",
                entries,
            )
        added = self.connection.total_changes - before
        self._count += added
        return added

    def close(self):
        self.connection.close()
