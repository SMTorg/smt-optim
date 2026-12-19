import unittest

import numpy as np
import smt.design_space as ds

from smt_optim.subsolvers.multistart import (
    mixvar_multistart_minimize,
    multistart_minimize,
    MultistartResult,
)


class TestMultistartMinimize(unittest.TestCase):
    """
    To be tested:
    - returns valid structure
    - best solution correctly selected
    - reproducibility
    - uses provided initial points
    - bounds are respected
    - single start edge case
    - constraint handling

    """

    def test_returns_valid_structure(self):

        def f(x):
            return np.sum(x**2)

        bounds = np.array([[-1, 1], [-1, 1]])

        res = multistart_minimize(f, bounds, n_start=5, seed=42)

        self.assertIsInstance(res, MultistartResult)

        self.assertEqual(res.multi_x0.shape, (5, 2))
        self.assertEqual(res.multi_x.shape, (5, 2))
        self.assertEqual(res.multi_f.shape, (5,))
        self.assertEqual(len(res.multi_sp_res), 5)

    def test_selects_best_solution(self):

        def f(x):
            return (x[0] - 0.2) ** 2

        bounds = np.array([[0.0, 1.0]])

        res = multistart_minimize(f, bounds, n_start=10, seed=1)

        self.assertAlmostEqual(res.x[0], 0.2, places=3)
        self.assertAlmostEqual(res.fun, f(res.x), places=10)

    def test_reproducibility(self):

        def rastrigin(x: np.ndarray) -> np.ndarray:

            ndim = x.ndim

            if ndim == 1:
                x = x.reshape(1, -1)

            n = x.shape[1]
            A = 10

            def temp(x):
                return x**2 - A * np.cos(2 * np.pi * x)

            temp_vec = np.vectorize(temp)
            value = A * n + np.sum(temp_vec(x), axis=1)

            if ndim == 1:
                value = value.item()

            return value

        bounds = np.array(
            [
                [-5.12, 5.12],
                [-5.12, 5.12],
            ]
        )

        res1 = multistart_minimize(rastrigin, bounds, seed=42)
        res2 = multistart_minimize(rastrigin, bounds, seed=42)

        np.testing.assert_allclose(res1.multi_x0, res2.multi_x0)
        np.testing.assert_allclose(res1.multi_x, res2.multi_x)

    def test_uses_provided_initial_points(self):

        def f(x):
            return np.sum(x**2)

        bounds = np.array([[-1, 1]])

        multi_x0 = np.array([[0.5], [-0.5]])

        res = multistart_minimize(f, bounds, multi_x0=multi_x0)

        np.testing.assert_allclose(res.multi_x0, multi_x0)

    def test_solution_within_bounds(self):

        def f(x):
            return x[0] ** 2

        bounds = np.array([[0.1, 1.0]])

        res = multistart_minimize(f, bounds, n_start=5)

        self.assertTrue(np.all(res.multi_x >= 0.0))
        self.assertTrue(np.all(res.multi_x <= 1.0))

    def test_single_start(self):

        def f(x):
            return x[0] ** 2

        bounds = np.array([[-1, 1]])

        res = multistart_minimize(f, bounds, n_start=1)

        self.assertEqual(res.multi_x.shape[0], 1)


class TestMixvarMultistartMinimize(unittest.TestCase):
    """
    To be tested:
    - starting points are sampled in the scaled design space
    - constraint violation (RSCV) is computed at the optimized points
    - best feasible solution correctly selected

    """

    def test_starting_points_are_scaled(self):
        design_space = ds.DesignSpace(
            [ds.FloatVariable(10.0, 20.0), ds.IntegerVariable(0, 3)]
        )

        # optimum at x = 0.3 in the scaled design space
        def f(x):
            return (x[0] - 0.3) ** 2

        res = mixvar_multistart_minimize(
            f, design_space, n_start=5, seed=0, method="SLSQP"
        )

        # continuous variables are scaled between 0 and 1
        self.assertTrue(np.all(res.multi_x0[:, 0] >= 0.0))
        self.assertTrue(np.all(res.multi_x0[:, 0] <= 1.0))

        # integer variables are not scaled
        self.assertGreater(np.max(res.multi_x0[:, 1]), 1.0)

        self.assertAlmostEqual(res.x[0], 0.3, places=3)

    def test_rscv_of_optimized_points(self):
        design_space = ds.DesignSpace(
            [ds.FloatVariable(0.0, 1.0), ds.IntegerVariable(0, 3)]
        )

        def f(x):
            return (x[0] - 0.1) ** 2 + x[1]

        # feasible when x[0] >= 0.7 and x[0] = 0.8
        def ineq(x):
            return x[0] - 0.7

        def eq(x):
            return x[0] - 0.8

        constraints = [{"type": "ineq", "fun": ineq}, {"type": "eq", "fun": eq}]

        res = mixvar_multistart_minimize(
            f, design_space, constraints, n_start=5, seed=0, method="SLSQP"
        )

        expected = [min(0, ineq(x)) ** 2 + eq(x) ** 2 for x in res.multi_x]
        np.testing.assert_allclose(res.multi_rscv, expected, atol=1e-12)

        np.testing.assert_allclose(res.multi_rscv, 0.0, atol=1e-8)

    def test_selects_best_feasible_solution(self):
        design_space = ds.DesignSpace(
            [ds.FloatVariable(0.0, 1.0), ds.IntegerVariable(0, 3)]
        )

        def f(x):
            return (x[0] - 0.1) ** 2 + x[1]

        def cstr(x):
            return x[0] - 0.7

        res = mixvar_multistart_minimize(
            f,
            design_space,
            [{"type": "ineq", "fun": cstr}],
            n_start=8,
            seed=0,
            method="COBYLA",
        )

        feasible = np.array([cstr(x) >= 0.0 for x in res.multi_x])
        self.assertTrue(np.any(feasible))
        self.assertGreaterEqual(cstr(res.x), 0.0)
        self.assertAlmostEqual(res.fun, np.min(res.multi_f[feasible]))


if __name__ == "__main__":
    unittest.main()
