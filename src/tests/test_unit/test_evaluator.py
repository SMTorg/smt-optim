import unittest

import numpy as np

from smt_optim.acquisition_strategies import MFSEGO
from smt_optim.core import (
    ConstraintConfig,
    Driver,
    DriverConfig,
    Evaluator,
    ObjectiveConfig,
    Problem,
    State,
)
from smt_optim.surrogate_models import SmtAutoModel


def sphere(x):
    return float(np.sum(x**2))


def make_problem():
    # a lambda constraint: the parallel evaluations must handle closures
    shift = 0.5
    return Problem(
        obj_configs=[ObjectiveConfig(objective=[sphere], surrogate=SmtAutoModel)],
        design_space=np.array([[-1.0, 1.0], [-1.0, 1.0]]),
        cstr_configs=[
            ConstraintConfig(
                constraint=[lambda x: float(x[0] - shift)],
                upper=0.0,
                surrogate=SmtAutoModel,
            )
        ],
    )


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).uniform(-1.0, 1.0, (4, 2))

    def evaluate(self, infill, **kwargs):
        problem = make_problem()
        state = State(problem)
        state.iter = 1  # an iteration of the strategy, not the initial DoE
        Evaluator(problem, **kwargs).sample_func(infill, state)
        return state

    def test_parallel_matches_sequential(self):
        seq = self.evaluate([self.x]).dataset.export_as_dict()
        par = self.evaluate([self.x], n_jobs=2).dataset.export_as_dict()

        # same samples, in the order of the infill
        np.testing.assert_array_equal(par["x"], self.x)
        for key in ("x", "obj", "cstr", "rscv"):
            np.testing.assert_array_equal(par[key], seq[key])

    def test_budget_per_point(self):
        state = self.evaluate([self.x])

        self.assertEqual(state.budget, 4)
        np.testing.assert_array_equal(
            state.dataset.export_as_dict()["budget"], [1, 2, 3, 4]
        )

    def test_budget_per_batch(self):
        state = self.evaluate([self.x], n_jobs=2)

        # the parallel batch costs one evaluation, and every sample is in that batch
        self.assertEqual(state.budget, 1)
        np.testing.assert_array_equal(
            state.dataset.export_as_dict()["budget"], [1, 1, 1, 1]
        )

    def test_budget_per_batch_all_cpus(self):
        # n_jobs=-1 (all the CPUs) is parallel too: the batch costs one evaluation
        state = self.evaluate([self.x], n_jobs=-1)

        self.assertEqual(state.budget, 1)

    def test_empty_infill(self):
        state = self.evaluate([None], n_jobs=2)

        self.assertEqual(state.budget, 0)
        self.assertEqual(len(state.dataset.samples), 0)


class TestDriverParallelBudget(unittest.TestCase):
    def test_initial_doe_counted_per_point(self):
        driver = Driver(
            problem=make_problem(),
            config=DriverConfig(
                max_iter=100,
                max_budget=7,
                nt_init=5,
                seed=0,
                n_jobs_eval=2,
                results_dir=None,
            ),
            strategy=MFSEGO,
        )
        state = driver.optimize()

        # DoE of 5 points counted one by one, then one point per MFSEGO iteration
        budget = state.dataset.export_as_dict()["budget"]
        np.testing.assert_array_equal(budget, [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(state.budget, 7)


class TestDriverParallelOptions(unittest.TestCase):
    def test_n_jobs_eval_passed_to_evaluator(self):
        driver = Driver(
            problem=make_problem(),
            config=DriverConfig(max_iter=1, nt_init=5, n_jobs_eval=2, results_dir=None),
            strategy=MFSEGO,
        )

        self.assertEqual(driver.evaluator.n_jobs, 2)


class CountingEvaluator(Evaluator):
    """A custom evaluator: evaluates the points itself and counts the batches."""

    def __init__(self, problem):
        super().__init__(problem)
        self.batch_sizes = []

    def run(self, points):
        self.batch_sizes.append(len(points))
        return super().run(points)


class TestCustomEvaluator(unittest.TestCase):
    def test_driver_uses_custom_evaluator(self):
        problem = make_problem()
        evaluator = CountingEvaluator(problem)
        driver = Driver(
            problem=problem,
            config=DriverConfig(max_iter=2, nt_init=5, seed=0, results_dir=None),
            strategy=MFSEGO,
            evaluator=evaluator,
        )
        state = driver.optimize()

        # the DoE, then one point per MFSEGO iteration, all through the custom run
        self.assertIs(driver.evaluator, evaluator)
        self.assertEqual(evaluator.batch_sizes, [5, 1, 1])
        # the bookkeeping is unchanged
        self.assertEqual(len(state.dataset.samples), 7)
        self.assertEqual(state.budget, 7)


if __name__ == "__main__":
    unittest.main()
