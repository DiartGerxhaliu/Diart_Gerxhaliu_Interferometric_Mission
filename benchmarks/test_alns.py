import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks.alns_search import (
    AdaptiveOperatorPolicy,
    EliteArchive,
    Evaluation,
    EvaluationCache,
    accept_candidate,
    acceptance_probability,
    adapt_destroy_size,
    build_candidate_batch,
    candidate_acceptance_probability,
    choose_destroy_size,
    cool_temperature,
    estimate_initial_temperature,
    estimate_maximum_temperature,
    evaluate_candidate_batch,
    median_positive_delta,
    positive_fitness_deltas,
    read_checkpoint,
    reheat_temperature,
    restore_temperature_state,
    temperature_for_delta,
    update_current,
    write_checkpoint,
)
from benchmarks.discrete_local_search import (
    DiscreteFormation,
    make_satellite_actions,
)
from benchmarks.run_alns import _load_resume, _make_parser, _upgrade_stats
from src.evaluation.constraints import is_inside_observation_bounds
from src.evaluation.gpu import gpu_fitness_batch
from src.evaluation.objectives import observation_scores


class ALNSTests(unittest.TestCase):
    @staticmethod
    def _marker_signature(candidate, n_sat):
        states = np.asarray(candidate).reshape(6, n_sat).T
        return np.rint(states[:, 0]).astype(np.uint8).tobytes()

    def _synergy_batch(self):
        n_sat = 2
        base = np.zeros(6 * n_sat, dtype=np.float64)
        alternatives = {}
        for satellite in range(n_sat):
            state = np.zeros(6, dtype=np.float64)
            state[0] = 1.0
            alternatives[satellite] = [(state, 1.0)]
        return build_candidate_batch(
            base,
            n_sat,
            (0, 1),
            alternatives,
            candidate_count=8,
            greedy_fraction=0.6,
            rng=np.random.default_rng(9),
            signature_for=lambda candidate: self._marker_signature(
                candidate, n_sat
            ),
        )

    def test_coordinated_moves_can_improve_when_individual_moves_are_worse(self):
        batch = self._synergy_batch()

        def score(candidates):
            fitnesses = []
            for candidate in candidates:
                changed = np.count_nonzero(
                    candidate.reshape(6, 2)[0]
                )
                fitnesses.append(-1.0 if changed == 2 else 1.0)
            return np.asarray(fitnesses), np.ones((len(candidates), 3))

        cache = EvaluationCache()
        result = evaluate_candidate_batch(
            batch, cache, score, batch_size=4, evaluation_limit=8
        )
        self.assertEqual(len(batch.candidates), 1)
        self.assertEqual(batch.duplicates, batch.generated - 1)
        self.assertEqual(acceptance_probability(1.0, 0.0, 1.0), np.exp(-1.0))
        self.assertEqual(result.evaluations[0].fitness, -1.0)
        singles = np.zeros((2, 12), dtype=np.float64)
        singles[0, 0] = 1.0
        singles[1, 1] = 1.0
        self.assertTrue(np.all(score(singles)[0] > -1.0))

    def test_destroy_and_repair_can_coordinate_three_satellites(self):
        n_sat = 3
        base = np.zeros(6 * n_sat, dtype=np.float64)
        alternatives = {}
        for satellite in range(n_sat):
            state = np.zeros(6, dtype=np.float64)
            state[0] = 1.0
            alternatives[satellite] = [(state, 1.0)]
        batch = build_candidate_batch(
            base,
            n_sat,
            (0, 1, 2),
            alternatives,
            candidate_count=8,
            greedy_fraction=0.6,
            rng=np.random.default_rng(10),
            signature_for=lambda candidate: self._marker_signature(
                candidate, n_sat
            ),
        )

        def score(candidates):
            fitnesses = [
                -2.0
                if np.count_nonzero(candidate.reshape(6, n_sat)[0]) == 3
                else 1.0
                for candidate in candidates
            ]
            return np.asarray(fitnesses), np.ones((len(candidates), 3))

        result = evaluate_candidate_batch(
            batch, EvaluationCache(), score, batch_size=4, evaluation_limit=8
        )
        self.assertEqual(len(batch.candidates), 1)
        self.assertEqual(result.evaluations[0].fitness, -2.0)

    def test_simulated_annealing_accepts_and_rejects_worse_moves_by_temperature(self):
        self.assertTrue(
            accept_candidate(
                0.1, 0.0, 100.0,
                np.random.default_rng(0),
            )
        )
        self.assertFalse(
            accept_candidate(
                0.1, 0.0, 1e-4,
                np.random.default_rng(0),
            )
        )
        self.assertTrue(
            accept_candidate(0.0, 0.0, 1e-12, np.random.default_rng(1))
        )

    def test_logged_acceptance_probability_matches_the_fitness_delta_and_temperature(self):
        delta = 0.0083
        temperature = estimate_initial_temperature(
            [0.0035, 0.0083, 0.013], 0.0
        )
        self.assertAlmostEqual(
            temperature,
            delta / -np.log(0.35),
        )
        self.assertAlmostEqual(
            candidate_acceptance_probability(
                delta, 0.0, temperature
            ),
            0.35,
        )
        self.assertEqual(
            candidate_acceptance_probability(
                -1.0, 0.0, 1e-8
            ),
            1.0,
        )
        self.assertGreater(
            candidate_acceptance_probability(0.013, 0.0, temperature),
            0.0,
        )
        self.assertLess(
            candidate_acceptance_probability(0.013, 0.0, temperature),
            candidate_acceptance_probability(0.0035, 0.0, temperature),
        )

    def test_initial_temperature_uses_robust_positive_delta_and_safe_fallbacks(self):
        observed = positive_fitness_deltas(
            [-2.0, -1.9965, -1.987, -1.992, np.nan, np.inf],
            -2.0,
        )
        self.assertAlmostEqual(median_positive_delta(observed), 0.008)
        temperature = estimate_initial_temperature(
            [-2.0, -1.9965, -1.987, -1.992, np.nan, np.inf],
            -2.0,
        )
        self.assertTrue(np.isfinite(temperature))
        self.assertGreater(temperature, 0.0)
        fallback = estimate_initial_temperature([0.0, -1.0, np.nan], 0.0)
        self.assertAlmostEqual(fallback, 1e-3 / -np.log(0.35))
        self.assertTrue(np.isfinite(temperature_for_delta(1e308, 0.35)))

    def test_temperature_cooling_and_reheating_stay_within_observed_scale(self):
        delta = 0.0083
        initial = estimate_initial_temperature([delta], 0.0)
        maximum = estimate_maximum_temperature(delta, initial)
        self.assertAlmostEqual(np.exp(-delta / maximum), 0.65)

        cooled = cool_temperature(initial, 0.5, initial * 0.1)
        self.assertEqual(cooled, initial * 0.5)
        reheated = reheat_temperature(cooled, initial, maximum, 1)
        self.assertGreaterEqual(reheated, cooled)
        self.assertLessEqual(reheated, maximum)
        self.assertEqual(
            reheat_temperature(reheated, initial, maximum, 100),
            maximum,
        )
        self.assertEqual(
            cool_temperature(cooled, 0.01, initial * 0.1),
            initial * 0.1,
        )

    def test_legacy_temperature_state_is_migrated_without_losing_search_state(self):
        temperature, initial, maximum, delta, source, migrated = (
            restore_temperature_state(
                3.0,
                0.41055246765590797,
                None,
                None,
                [
                    {"fitness_delta": 0.0035},
                    {"fitness_delta": 0.013},
                    {"fitness_delta": -0.02},
                ],
                configured_initial_temperature=None,
                initial_target_acceptance=0.35,
                reheat_target_acceptance=0.65,
                objective_quantum=1e-4,
            )
        )
        self.assertTrue(migrated)
        self.assertEqual(source, "checkpoint-history")
        self.assertAlmostEqual(delta, 0.00825)
        self.assertAlmostEqual(initial, delta / -np.log(0.35))
        self.assertAlmostEqual(maximum, delta / -np.log(0.65))
        self.assertLessEqual(temperature, maximum)

    def test_accepting_a_worse_current_move_does_not_replace_global_best(self):
        global_best = Evaluation(
            np.asarray([-1.0]), b"best", -2.0, np.asarray([1.0, 1.0, 1.0])
        )
        current = Evaluation(
            np.asarray([0.0]), b"current", 0.0, np.asarray([1.0, 1.0, 1.0])
        )
        worse = Evaluation(
            np.asarray([1.0]), b"worse", 0.1, np.asarray([0.9, 0.9, 0.9])
        )
        best_before = global_best
        accepted = accept_candidate(
            worse.fitness,
            current.fitness,
            100.0,
            np.random.default_rng(0),
        )

        current = update_current(current, worse, accepted)

        self.assertIs(current, worse)
        self.assertIs(global_best, best_before)
        self.assertEqual(global_best.fitness, -2.0)

    def test_destroy_size_increases_during_stagnation_and_decreases_after_progress(self):
        rng = np.random.default_rng(2)
        small = [
            adapt_destroy_size(3, 16, 40, 0, 50, rng)
            for _ in range(20)
        ]
        medium = [
            adapt_destroy_size(3, 16, 40, 50, 50, rng)
            for _ in range(20)
        ]
        large = [
            adapt_destroy_size(3, 16, 40, 150, 50, rng)
            for _ in range(20)
        ]
        recovered = [
            adapt_destroy_size(3, 16, 40, 150, 50, rng, improved=True)
            for _ in range(20)
        ]
        self.assertTrue(all(3 <= size <= 4 for size in small))
        self.assertTrue(all(5 <= size <= 6 for size in medium))
        self.assertTrue(all(12 <= size <= 16 for size in large))
        self.assertTrue(all(8 <= size <= 10 for size in recovered))
        weighted_sizes = [
            adapt_destroy_size(
                3, 16, 40, 0, 50, rng, weights={"3": 1.0, "4": 20.0}
            )
            for _ in range(100)
        ]
        self.assertGreater(weighted_sizes.count(4), weighted_sizes.count(3))

    def test_destroy_size_escalation_uses_global_stagnation(self):
        rng = np.random.default_rng(202)
        sizes = [
            choose_destroy_size(3, 16, 40, 150, 50, rng)
            for _ in range(24)
        ]
        self.assertTrue(all(12 <= size <= 16 for size in sizes))

    def test_operator_weights_learn_from_rewards(self):
        policy = AdaptiveOperatorPolicy()
        policy.reward("contribution", 5.0)
        policy.reward_destroy_size(4, 5.0)
        self.assertGreater(
            policy.weights["contribution"], policy.weights["random"]
        )
        self.assertGreater(policy.size_weights["4"], 1.0)
        restored = AdaptiveOperatorPolicy.from_dict(policy.to_dict())
        self.assertEqual(restored.weights, policy.weights)
        self.assertEqual(restored.size_weights, policy.size_weights)

    def test_candidate_deduplication_counts_unique_full_formations(self):
        batch = self._synergy_batch()
        self.assertEqual(len(set(batch.signatures)), len(batch.signatures))
        self.assertEqual(len(batch.candidates), 1)
        self.assertGreater(batch.duplicates, 0)
        self.assertEqual(batch.unique_formations_before_dedup, 1)
        self.assertEqual(
            batch.generated - batch.unique_formations_before_dedup,
            batch.duplicates,
        )
        self.assertEqual(
            len(batch.candidates), len(batch.signatures)
        )

    def test_candidate_batch_reports_repeated_and_diversity_filtered_proposals(self):
        n_sat = 8
        base = np.zeros(6 * n_sat, dtype=np.float64)
        alternatives = {}
        for satellite in range(n_sat):
            options = []
            for value in (1.0, 2.0):
                state = np.zeros(6, dtype=np.float64)
                state[0] = value
                options.append((state, value))
            alternatives[satellite] = options
        batch = build_candidate_batch(
            base,
            n_sat,
            tuple(range(n_sat)),
            alternatives,
            candidate_count=16,
            greedy_fraction=0.0,
            rng=np.random.default_rng(140),
            signature_for=lambda candidate: self._marker_signature(
                candidate, n_sat
            ),
        )

        self.assertGreaterEqual(
            batch.generated, batch.unique_formations_before_dedup
        )
        self.assertGreater(
            batch.generated - batch.unique_formations_before_dedup, 0
        )
        self.assertGreaterEqual(
            batch.unique_formations_before_dedup, len(batch.candidates)
        )
        self.assertGreater(batch.diversity_rejections, 0)
        self.assertGreater(batch.diversity_filtered, 0)
        self.assertLessEqual(batch.diversity_filtered, batch.diversity_rejections)
        self.assertEqual(len(batch.candidates), len(batch.signatures))

    def test_observation_bounds_are_enforced_for_repair_alternatives(self):
        rng = np.random.default_rng(23)
        maps = np.zeros((3, 3, 6), dtype=np.float64)
        maps[0, :, :3] = np.eye(3)
        maps[1, :, :3] = np.eye(3) * 0.8
        maps[1, :, 3:] = np.eye(3) * 0.1
        maps[2, :, :3] = np.eye(3) * 0.6
        maps[2, :, 3:] = np.eye(3) * -0.15
        candidate = rng.uniform(-0.4, 0.4, size=6 * 5)
        lower = np.full(candidate.size, -1.0)
        upper = np.full(candidate.size, 1.0)
        formation = DiscreteFormation(candidate, maps, 11, lower, upper)
        actions = make_satellite_actions(
            formation,
            0,
            np.eye(6) * 0.1,
            rng,
            candidate_limit=4,
        )

        self.assertTrue(
            is_inside_observation_bounds(formation.candidate, maps, 5)
        )
        self.assertTrue(actions)
        for state in actions:
            candidate_with_repair = formation.candidate.reshape(6, 5).copy()
            candidate_with_repair[:, 0] = state
            self.assertTrue(
                is_inside_observation_bounds(
                    candidate_with_repair.reshape(-1),
                    maps,
                    5,
                )
            )

    def test_elite_archive_keeps_distinct_formations(self):
        archive = EliteArchive(
            capacity=2, n_sat=4, minimum_different_satellites=2
        )

        def item(signature, fitness):
            return Evaluation(
                np.asarray([fitness]),
                signature,
                fitness,
                np.asarray([1.0, 1.0, 1.0]),
            )

        base = np.zeros((4, 3), dtype=np.uint8)
        near = base.copy()
        near[0, 0] = 1
        diverse = base.copy()
        diverse[1, 0] = 1
        diverse[2, 0] = 1
        self.assertTrue(archive.add(item(base.tobytes(), -1.0)))
        self.assertTrue(archive.add(item(near.tobytes(), -2.0)))
        self.assertEqual(len(archive.items), 1)
        self.assertTrue(archive.add(item(diverse.tobytes(), -0.5)))
        self.assertEqual(len(archive.items), 2)
        self.assertGreaterEqual(
            np.count_nonzero(
                np.any(
                    np.frombuffer(archive.items[0].signature, dtype=np.uint8).reshape(4, -1)
                    != np.frombuffer(archive.items[1].signature, dtype=np.uint8).reshape(4, -1),
                    axis=1,
                )
            ),
            2,
        )

    def test_elite_restart_excludes_global_and_current_formations(self):
        archive = EliteArchive(
            capacity=3, n_sat=6, minimum_different_satellites=2
        )
        signatures = []
        for satellite in (0, 2, 4):
            cells = np.zeros((6, 3), dtype=np.uint8)
            cells[satellite : satellite + 2, 0] = 1
            signature = cells.tobytes()
            signatures.append(signature)
            archive.add(
                Evaluation(
                    np.asarray([float(satellite)]),
                    signature,
                    float(satellite),
                    np.ones(3),
                )
            )

        self.assertEqual(archive.diversity_summary()["entries"], 3)
        self.assertGreaterEqual(
            archive.diversity_summary()["minimum_satellite_distance"], 2
        )
        selected = archive.choose(
            np.random.default_rng(5),
            exclude_signature=signatures[0],
            exclude_current_signature=signatures[1],
        )
        self.assertIsNotNone(selected)
        self.assertEqual(selected.signature, signatures[2])

    def test_checkpoint_roundtrip_preserves_rng_and_adaptive_policy(self):
        rng = np.random.default_rng(71)
        rng.random(3)
        policy = AdaptiveOperatorPolicy()
        policy.reward("weakest-observation", 2.0)
        policy.reward_destroy_size(8, 3.0)
        metadata = {"rng_state": rng.bit_generator.state, "policy": policy.to_dict()}
        arrays = {"current": np.asarray([1.0, 2.0])}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alns.checkpoint.npz"
            write_checkpoint(path, arrays, metadata)
            restored_arrays, restored_metadata = read_checkpoint(path)

        restored_rng = np.random.default_rng()
        restored_rng.bit_generator.state = restored_metadata["rng_state"]
        np.testing.assert_array_equal(restored_rng.random(8), rng.random(8))
        np.testing.assert_array_equal(restored_arrays["current"], arrays["current"])
        restored_policy = AdaptiveOperatorPolicy.from_dict(
            restored_metadata["policy"]
        )
        self.assertEqual(restored_policy.weights, policy.weights)
        self.assertEqual(restored_policy.size_weights, policy.size_weights)

    def test_legacy_checkpoint_stats_gain_new_fields_without_losing_counts(self):
        legacy_stats = {
            "iterations": 17,
            "evaluations": 2048,
            "global_improvements": 3,
            "by_destroy_size": {"4": {"attempts": 17}},
        }

        upgraded = _upgrade_stats(legacy_stats)

        self.assertEqual(upgraded["iterations"], 17)
        self.assertEqual(upgraded["evaluations"], 2048)
        self.assertEqual(upgraded["global_improvements"], 3)
        self.assertEqual(upgraded["by_destroy_size"], {"4": {"attempts": 17}})
        self.assertEqual(upgraded["actual_destroy_size_distribution"], {})
        self.assertEqual(upgraded["restarts"], [])

    def test_legacy_checkpoint_config_loads_with_temperature_defaults(self):
        legacy_config = {
            "batch_size": 8,
            "candidate_count": 4,
            "alternatives_per_satellite": 2,
            "greedy_fraction": 0.5,
            "minimum_destroy_size": 3,
            "maximum_destroy_size": 8,
            "initial_temperature": None,
            "cooling_rate": 0.995,
            "stagnation_threshold": 50,
            "elite_archive_size": 4,
            "checkpoint_every": 1,
            "lp_candidates_per_satellite": 0,
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "legacy.checkpoint.npz"
            output = Path(directory) / "result.npz"
            write_checkpoint(
                checkpoint,
                {"global_best_x": np.asarray([-1.55919])},
                {
                    "format_version": 1,
                    "case_id": "hard",
                    "output_path": str(output),
                    "config": legacy_config,
                    "seed": 239817,
                    "evaluation_budget": 10,
                    "evaluations": 2,
                },
            )
            args = _make_parser().parse_args(
                ["--resume", str(checkpoint)]
            )
            arrays, metadata, case, config, seed, budget, restored_output = (
                _load_resume(args)
            )

        self.assertEqual(case, "hard")
        self.assertEqual(seed, 239817)
        self.assertEqual(budget, 10)
        self.assertEqual(restored_output, output)
        self.assertEqual(
            config["initial_acceptance_target"], 0.35
        )
        self.assertEqual(
            config["reheat_acceptance_target"], 0.65
        )
        self.assertEqual(arrays["global_best_x"][0], -1.55919)
        self.assertEqual(metadata["evaluations"], 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for GPU agreement.")
    def test_cpu_and_gpu_objectives_agree(self):
        n_sat = 5
        grid_size = 11
        stms = np.zeros((3, 6, 6), dtype=np.float64)
        stms[0, :3, :3] = np.eye(3)
        stms[1, :3, :3] = np.eye(3) * 0.8
        stms[1, :3, 3:] = np.eye(3) * 0.1
        stms[2, :3, :3] = np.eye(3) * 0.6
        stms[2, :3, 3:] = np.eye(3) * -0.15
        problem = SimpleNamespace(
            n_sat=n_sat,
            grid_size=grid_size,
            n_meas=3,
            scaling_factor=1.0,
            inflation_factor=1.0,
            stms=stms,
        )
        candidate = np.random.default_rng(93).uniform(
            -0.35, 0.35, size=6 * n_sat
        )
        cpu = -float(observation_scores(candidate, problem).min())
        gpu = float(
            gpu_fitness_batch(candidate, problem).detach().cpu().numpy()[0]
        )
        self.assertAlmostEqual(cpu, gpu, delta=1e-10)

    def test_unique_evaluation_counter_ignores_cached_repeats(self):
        batch = self._synergy_batch()
        calls = []

        def scorer(candidates):
            calls.append(len(candidates))
            return np.full(len(candidates), -1.0), np.ones((len(candidates), 3))

        cache = EvaluationCache()
        first = evaluate_candidate_batch(batch, cache, scorer, 4, 4)
        second = evaluate_candidate_batch(batch, cache, scorer, 4, 4)
        self.assertEqual(first.scored, 1)
        self.assertEqual(second.scored, 0)
        self.assertEqual(second.cache_hits, 1)
        self.assertEqual(len(cache), 1)
        self.assertEqual(calls, [1])
        signatures, values = cache.to_arrays(2, 3)
        self.assertEqual(signatures.shape, (1, 2))
        self.assertEqual(values.shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
