import unittest

import numpy as np

from smt_optim.benchmarks.base import PymooWrapper
from smt_optim.core import ConstraintConfig, ObjectiveConfig, Problem
from smt_optim.core.state import State
from smt_optim.surrogate_models.smt import SmtAutoModel
from smt_optim.utils.multi_obj import PymooStateWrapper

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV


class TestParetoFront(unittest.TestCase):
    def test_constrained_benchmark(self):
        from smt_optim.benchmarks.multiobj.zdt_mf import MF_DTLZ5

        ref_point = np.array([2, 2])
        hv = HV(ref_point=ref_point)

        problem = MF_DTLZ5()
        problem.set_dim(4)

        problem.num_cstr = 0
        problem.constraints = []

        pymoo_prob = PymooWrapper(problem)

        algorithm = NSGA2(pop_size=100, seed=0)
        res_uncstr = minimize(pymoo_prob, algorithm, ("n_gen", 100), seed=0)

        problem = MF_DTLZ5()
        problem.set_dim(4)

        pymoo_prob = PymooWrapper(problem)

        algorithm = NSGA2(pop_size=100, seed=0)
        res_cstr = minimize(pymoo_prob, algorithm, ("n_gen", 100), seed=0)

        self.assertLess(hv.do(res_cstr.F), hv.do(res_uncstr.F))


class LinearModel:
    def predict_values(self, x):
        return x[:, :1].copy()


class ConstantModel:
    def __init__(self, mu, var):
        self.mu = mu
        self.var = var

    def predict_values(self, x):
        return np.full((x.shape[0], 1), self.mu)

    def predict_variances(self, x):
        return np.full((x.shape[0], 1), self.var)


class TestPymooStateWrapper(unittest.TestCase):
    """
    To be tested:
    - lower and upper bounds of the same constraint
    - each equality constraint is compared to its own value
    - equality constraint followed by an inequality constraint
    - constraints with and without relaxation

    """

    def test_lower_and_upper_bounds(self):
        problem = Problem(
            obj_configs=[ObjectiveConfig([lambda x: 0.0], SmtAutoModel)],
            design_space=np.array([[0.0, 1.0], [0.0, 1.0]]),
            cstr_configs=[
                ConstraintConfig(
                    [lambda x: 0.0], lower=0.2, upper=0.6, surrogate=SmtAutoModel
                )
            ],
        )
        state = State(problem)
        state.obj_models = [LinearModel()]
        state.cstr_models = [LinearModel()]
        # scaled bounds, normally set when the dataset is scaled
        state.cstr_lower = np.array([0.2])
        state.cstr_upper = np.array([0.6])

        pymoo_prob = PymooStateWrapper(state, scaled=True, train=False)

        x = np.array([[0.0, 0.5], [0.4, 0.5], [0.9, 0.5]])
        out = dict()
        pymoo_prob._evaluate(x, out)

        # one column per bound, feasible when G <= 0
        np.testing.assert_allclose(out["G"][:, 0], 0.2 - x[:, 0])
        np.testing.assert_allclose(out["G"][:, 1], x[:, 0] - 0.6)

        # only the middle point satisfies both bounds
        np.testing.assert_array_equal(
            np.all(out["G"] <= 0, axis=1), [False, True, False]
        )

    def evaluate_equality(self, cstr_configs, cstr_equal):
        problem = Problem(
            obj_configs=[ObjectiveConfig([lambda x: 0.0], SmtAutoModel)],
            design_space=np.array([[0.0, 1.0]]),
            cstr_configs=cstr_configs,
        )
        state = State(problem)
        state.obj_models = [ConstantModel(0.0, 0.0)]
        state.cstr_models = [ConstantModel(2.0, 0.0), ConstantModel(5.0, 0.0)]
        # scaled bounds, normally set when the dataset is scaled
        state.cstr_equal = np.array(cstr_equal)
        state.cstr_lower = np.array([np.nan, np.nan])
        state.cstr_upper = np.array([np.nan, 1.0])

        pymoo_prob = PymooStateWrapper(state, scaled=True, train=False)
        out = dict()
        pymoo_prob._evaluate(np.array([[0.5]]), out)
        return out["H"][0]

    def test_multiple_equality_constraints(self):
        cstr_configs = [
            ConstraintConfig([lambda x: 0.0], equal=20.0, surrogate=SmtAutoModel),
            ConstraintConfig([lambda x: 0.0], equal=40.0, surrogate=SmtAutoModel),
        ]

        # each constraint is compared to its own scaled value
        h = self.evaluate_equality(cstr_configs, [2.0, 4.0])
        np.testing.assert_allclose(h, [2.0 - 2.0, 5.0 - 4.0])

    def test_equality_before_inequality_constraint(self):
        cstr_configs = [
            ConstraintConfig([lambda x: 0.0], equal=20.0, surrogate=SmtAutoModel),
            ConstraintConfig([lambda x: 0.0], upper=10.0, surrogate=SmtAutoModel),
        ]

        h = self.evaluate_equality(cstr_configs, [1.5, np.nan])
        np.testing.assert_allclose(h, [2.0 - 1.5])

    def evaluate_relaxed(self, relax):
        # constraint 0: g(x) <= 1.0, constraint 1: g(x) >= 10.0
        problem = Problem(
            obj_configs=[ObjectiveConfig([lambda x: 0.0], SmtAutoModel)],
            design_space=np.array([[0.0, 1.0]]),
            cstr_configs=[
                ConstraintConfig([lambda x: 0.0], upper=1.0, surrogate=SmtAutoModel),
                ConstraintConfig([lambda x: 0.0], lower=10.0, surrogate=SmtAutoModel),
            ],
        )
        state = State(problem)
        state.obj_models = [ConstantModel(0.0, 0.0)]
        # mu=2.0 and var=4.0 (so s=2.0) for both constraints
        state.cstr_models = [ConstantModel(2.0, 4.0), ConstantModel(2.0, 4.0)]
        state.cstr_lower = np.array([np.nan, 10.0])
        state.cstr_upper = np.array([1.0, np.nan])

        pymoo_prob = PymooStateWrapper(state, scaled=True, train=False, relax=relax)
        out = dict()
        pymoo_prob._evaluate(np.array([[0.5]]), out)
        # columns of G: the lower bounds, then the upper bounds
        return out["G"][0]

    def test_relaxation(self):
        g_lower, g_upper = self.evaluate_relaxed(relax=3.0)

        # Lower bound: g(x) >= 10.0
        # Relaxed should be: g(x) + 3s >= 10.0 => 2.0 + 3*2.0 = 8.0 >= 10.0 (False, violation)
        # Pymoo G: 10.0 - 8.0 = 2.0 <= 0
        self.assertAlmostEqual(g_lower, 2.0)

        # Upper bound: g(x) <= 1.0
        # Relaxed should be: g(x) - 3s <= 1.0 => 2.0 - 3*2.0 = -4.0 <= 1.0 (True!)
        # Pymoo G: -4.0 - 1.0 = -5.0 <= 0
        self.assertAlmostEqual(g_upper, -5.0)

    def test_no_relaxation(self):
        g_lower, g_upper = self.evaluate_relaxed(relax=0.0)

        # Lower bound: 2.0 >= 10.0 (False) => Pymoo G: 10.0 - 2.0 = 8.0 <= 0
        self.assertAlmostEqual(g_lower, 8.0)

        # Upper bound: 2.0 <= 1.0 (False) => Pymoo G: 2.0 - 1.0 = 1.0 <= 0
        self.assertAlmostEqual(g_upper, 1.0)


if __name__ == "__main__":
    unittest.main()
