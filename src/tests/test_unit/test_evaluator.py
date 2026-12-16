import csv
import os
import shutil
import tempfile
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


def make_problem(objective=sphere, costs=None):
    # a lambda constraint: the parallel evaluations must handle closures
    shift = 0.5
    return Problem(
        obj_configs=[ObjectiveConfig(objective=[objective], surrogate=SmtAutoModel)],
        design_space=np.array([[-1.0, 1.0], [-1.0, 1.0]]),
        cstr_configs=[
            ConstraintConfig(
                constraint=[lambda x: float(x[0] - shift)],
                upper=0.0,
                surrogate=SmtAutoModel,
            )
        ],
        costs=costs,
    )


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).uniform(-1.0, 1.0, (4, 2))

    def evaluate(self, infill, costs=None, iteration=1, **kwargs):
        problem = make_problem(costs=costs)
        state = State(problem)
        state.iter = iteration  # 1: an iteration of the strategy, 0: the initial DoE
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

    def test_budget_per_batch_user_cost(self):
        # a user-defined cost is respected: a batch costs one evaluation
        self.assertEqual(self.evaluate([self.x], costs=[3.0]).budget, 12.0)
        self.assertEqual(self.evaluate([self.x], costs=[3.0], n_jobs=2).budget, 3.0)

    def test_initial_doe(self):
        # sequential and counted point by point by default, one batch with parallel_doe
        self.assertEqual(self.evaluate([self.x], iteration=0, n_jobs=2).budget, 4)
        state = self.evaluate([self.x], iteration=0, n_jobs=2, parallel_doe=True)
        self.assertEqual(state.budget, 1)

    def test_processes_used(self):
        problem = make_problem()
        state = State(problem)

        # the initial DoE is evaluated by one process by default, by n_jobs with parallel_doe
        for parallel_doe, iteration, expected in [
            (False, 0, 1),
            (True, 0, 2),
            (False, 1, 2),
        ]:
            evaluator = CountingEvaluator(problem, n_jobs=2, parallel_doe=parallel_doe)
            state.iter = iteration
            evaluator.sample_func([self.x], state)
            self.assertEqual(evaluator.n_jobs_used, [expected])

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

    def test_parallel_doe(self):
        driver = Driver(
            problem=make_problem(),
            config=DriverConfig(
                max_iter=100,
                max_budget=3,
                nt_init=5,
                seed=0,
                n_jobs_eval=2,
                parallel_doe=True,
                results_dir=None,
            ),
            strategy=MFSEGO,
        )
        state = driver.optimize()

        # DoE of 5 points evaluated in parallel as one batch, then one point per iteration
        budget = state.dataset.export_as_dict()["budget"]
        np.testing.assert_array_equal(budget, [1, 1, 1, 1, 1, 2, 3])
        self.assertEqual(state.budget, 3)


class TestLogging(unittest.TestCase):
    def setUp(self):
        self.res_path = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.res_path)
        self.x = np.array([[0.0, 0.0], [0.1, 0.0], [0.9, 0.0], [0.2, 0.0]])

    def logged_x(self):
        with open(os.path.join(self.res_path, "doe.csv")) as file:
            rows = list(csv.DictReader(file))
        return np.array([[float(row["x0"]), float(row["x1"])] for row in rows])

    def test_samples_logged_before_a_failure(self):
        def failing(x):
            if x[0] > 0.5:
                raise RuntimeError("simulation failed")
            return float(np.sum(x**2))

        problem = make_problem(objective=failing)
        state = State(problem)
        evaluator = Evaluator(problem, res_path=self.res_path)

        # the 3rd point fails: the 2 points evaluated before are kept and logged
        with self.assertRaises(RuntimeError):
            evaluator.sample_func([self.x], state)

        self.assertEqual(len(state.dataset.samples), 2)
        np.testing.assert_array_equal(self.logged_x(), self.x[:2])

    def test_parallel_samples_logged_in_order(self):
        problem = make_problem()
        state = State(problem)
        Evaluator(problem, res_path=self.res_path, n_jobs=2).sample_func(
            [self.x], state
        )

        np.testing.assert_array_equal(self.logged_x(), self.x)


class TestDriverParallelOptions(unittest.TestCase):
    def test_n_jobs_eval_passed_to_evaluator(self):
        driver = Driver(
            problem=make_problem(),
            config=DriverConfig(
                max_iter=1,
                nt_init=5,
                n_jobs_eval=2,
                parallel_doe=True,
                results_dir=None,
            ),
            strategy=MFSEGO,
        )

        self.assertEqual(driver.evaluator.n_jobs, 2)
        self.assertTrue(driver.evaluator.parallel_doe)


class CountingEvaluator(Evaluator):
    """A custom evaluator: records the size of each batch and the processes used."""

    def __init__(self, problem, **kwargs):
        super().__init__(problem, **kwargs)
        self.batch_sizes = []
        self.n_jobs_used = []

    def run(self, points, n_jobs):
        self.batch_sizes.append(len(points))
        self.n_jobs_used.append(n_jobs)
        return super().run(points, n_jobs)


class TestCustomEvaluator(unittest.TestCase):
    def test_config_applied_to_custom_evaluator(self):
        problem = make_problem()
        evaluator = CountingEvaluator(problem, n_jobs=8)
        driver = Driver(
            problem=problem,
            config=DriverConfig(
                max_iter=1,
                nt_init=5,
                n_jobs_eval=2,
                parallel_doe=True,
                results_dir=None,
            ),
            strategy=MFSEGO,
            evaluator=evaluator,
        )

        # the settings of the config win over those of the given evaluator
        self.assertEqual(driver.evaluator.n_jobs, 2)
        self.assertTrue(driver.evaluator.parallel_doe)
        self.assertIsNone(driver.evaluator.res_path)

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
