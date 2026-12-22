import unittest

import numpy as np

from smt_optim.acquisition_strategies import AcquisitionStrategy
from smt_optim.core import Driver, DriverConfig, ObjectiveConfig, Problem
from smt_optim.surrogate_models.smt import SmtAutoModel

NT_INIT = 4


class RandomStrategy(AcquisitionStrategy):
    def __init__(self, state, seed=None):
        super().__init__()
        self.rng = np.random.default_rng(seed)

    def validate_config(self, state):
        pass

    def get_infill(self, state):
        return [self.rng.random((1, state.problem.num_dim))]


class TestStopCriteria(unittest.TestCase):
    """
    To be tested:
    - stops at max_iter when only max_iter is given
    - stops at max_budget when only max_budget is given
    - stops at the first limit reached when both are given
    - error before the initial DoE when no limit is given

    """

    def setUp(self):
        self.num_eval = 0

    def objective(self, x):
        self.num_eval += 1
        return float(np.sum(x**2))

    def run_driver(self, **kwargs):
        problem = Problem(
            obj_configs=[ObjectiveConfig([self.objective], surrogate=SmtAutoModel)],
            design_space=np.array([[0.0, 1.0], [0.0, 1.0]]),
        )
        config = DriverConfig(nt_init=NT_INIT, seed=0, **kwargs)
        return Driver(problem, config, RandomStrategy, strategy_kwargs={}).optimize()

    def test_max_iter_only(self):
        state = self.run_driver(max_iter=2)
        self.assertEqual(state.iter, 2)

    def test_max_budget_only(self):
        # the initial DoE is included in the budget
        state = self.run_driver(max_budget=NT_INIT + 3)
        self.assertEqual(state.iter, 3)
        self.assertEqual(state.budget, NT_INIT + 3)

    def test_first_limit_reached(self):
        state = self.run_driver(max_iter=1, max_budget=NT_INIT + 3)
        self.assertEqual(state.iter, 1)

        state = self.run_driver(max_iter=3, max_budget=NT_INIT + 1)
        self.assertEqual(state.iter, 1)

    def test_no_stopping_criterion(self):
        with self.assertRaises(ValueError):
            self.run_driver()

        # raised before the evaluation of the initial DoE
        self.assertEqual(self.num_eval, 0)


if __name__ == "__main__":
    unittest.main()
