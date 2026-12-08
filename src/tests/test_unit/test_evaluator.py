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


def sphere_lf(x):
    return float(np.sum(x**2)) + 0.1


def make_problem(num_fidelity=1):
    objective = [sphere] if num_fidelity == 1 else [sphere_lf, sphere]
    # a lambda constraint: the parallel evaluations must handle closures
    shift = 0.5
    constraint = [lambda x: float(x[0] - shift)] * num_fidelity
    return Problem(
        obj_configs=[ObjectiveConfig(objective=objective, surrogate=SmtAutoModel)],
        design_space=np.array([[-1.0, 1.0], [-1.0, 1.0]]),
        cstr_configs=[
            ConstraintConfig(constraint=constraint, upper=0.0, surrogate=SmtAutoModel)
        ],
        costs=None if num_fidelity == 1 else [1.0, 5.0],
    )


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).uniform(-1.0, 1.0, (4, 2))

    def evaluate(self, infill, num_fidelity=1, **kwargs):
        problem = make_problem(num_fidelity)
        state = State(problem)
        Evaluator(problem, **kwargs).sample_func(infill, state)
        return state

    def test_parallel_matches_sequential(self):
        seq = self.evaluate([self.x]).dataset.export_as_dict()
        par = self.evaluate([self.x], n_jobs=2).dataset.export_as_dict()

        # same samples, in the order of the infill
        np.testing.assert_array_equal(par["x"], self.x)
        for key in ("x", "obj", "cstr", "rscv", "budget"):
            np.testing.assert_array_equal(par[key], seq[key])

    def test_budget_per_point(self):
        state = self.evaluate([self.x])

        self.assertEqual(state.budget, 4)
        np.testing.assert_array_equal(
            state.dataset.export_as_dict()["budget"], [1, 2, 3, 4]
        )

    def test_budget_per_batch(self):
        state = self.evaluate([self.x], n_jobs=2, budget_per_batch=True)

        # the batch costs one evaluation, and every sample is in that batch
        self.assertEqual(state.budget, 1)
        np.testing.assert_array_equal(
            state.dataset.export_as_dict()["budget"], [1, 1, 1, 1]
        )

    def test_budget_per_batch_multi_fidelity(self):
        # the batch costs its most expensive level
        state = self.evaluate(
            [self.x[:2], self.x[2:3]], num_fidelity=2, budget_per_batch=True
        )
        self.assertEqual(state.budget, 5.0)

        state = self.evaluate([self.x[:2], None], num_fidelity=2, budget_per_batch=True)
        self.assertEqual(state.budget, 1.0)

    def test_empty_infill(self):
        state = self.evaluate([None], budget_per_batch=True)

        self.assertEqual(state.budget, 0)
        self.assertEqual(len(state.dataset.samples), 0)


class TestDriverBudgetPerBatch(unittest.TestCase):
    def test_initial_doe_is_one_batch(self):
        driver = Driver(
            problem=make_problem(),
            config=DriverConfig(
                max_iter=100,
                max_budget=3,
                nt_init=5,
                seed=0,
                n_jobs_eval=2,
                budget_per_batch=True,
                results_dir=None,
            ),
            strategy=MFSEGO,
        )
        state = driver.optimize()

        # DoE (1 batch of 5 points), then one point per MFSEGO iteration
        budget = state.dataset.export_as_dict()["budget"]
        np.testing.assert_array_equal(budget, [1, 1, 1, 1, 1, 2, 3])
        self.assertEqual(state.budget, 3)


class TestDriverParallelOptions(unittest.TestCase):
    def test_options_passed_separately(self):
        driver = Driver(
            problem=make_problem(),
            config=DriverConfig(
                max_iter=1, nt_init=5, n_jobs_eval=2, n_jobs_train=3, results_dir=None
            ),
            strategy=MFSEGO,
        )

        # evaluations and model training each get their own number of processes
        self.assertEqual(driver.evaluator.n_jobs, 2)
        self.assertEqual(driver.state.n_jobs, 3)


if __name__ == "__main__":
    unittest.main()
