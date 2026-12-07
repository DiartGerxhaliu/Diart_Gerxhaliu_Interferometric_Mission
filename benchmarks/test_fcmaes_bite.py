import unittest

from benchmarks.run_fcmaes_bite import evaluation_budgets


class FcmaesBudgetTests(unittest.TestCase):
    def test_split_is_reproducible_and_uses_the_full_budget(self):
        first = evaluation_budgets(5_000_000, 20261206)
        self.assertEqual(first, evaluation_budgets(5_000_000, 20261206))
        self.assertEqual(sum(first), 5_000_000)
        self.assertTrue(all(value > 0 for value in first))

    def test_split_rejects_budgets_too_small_for_both_stages(self):
        with self.assertRaisesRegex(ValueError, "at least two evaluations"):
            evaluation_budgets(1, 7)


if __name__ == "__main__":
    unittest.main()
