import unittest

import numpy as np

from smt_optim.core import Problem
from smt_optim.core import ObjectiveConfig, ConstraintConfig, DriverConfig, Driver

from smt_optim.surrogate_models.smt import SmtAutoModel

from smt_optim.acquisition_functions import init_q_ei
from smt_optim.acquisition_strategies import qSEGO


def branin(x: np.ndarray) -> float:
    x = np.atleast_2d(x)
    a, b, c = 1.0, 5.1 / (4 * np.pi**2), 5 / np.pi
    r, s, t = 6.0, 10.0, 1 / (8 * np.pi)
    value = (
        a * (x[:, 1] - b * x[:, 0] ** 2 + c * x[:, 0] - r) ** 2
        + s * (1 - t) * np.cos(x[:, 0])
        + s
    )
    return value.item()


# constrained problem: Rosenbrock inside the unit disk
def rosenbrock(x: np.ndarray) -> float:
    x = np.atleast_2d(x)
    value = (1 - x[:, 0]) ** 2 + 100 * (x[:, 1] - x[:, 0] ** 2) ** 2
    return value.item()


def disk(x: np.ndarray) -> float:
    x = np.atleast_2d(x)
    value = x[:, 0] ** 2 + x[:, 1] ** 2 - 1
    return value.item()


XT_INIT = np.array(
    [
        [-3.0, 12.0],
        [0.0, 3.0],
        [2.0, 8.0],
        [5.0, 1.0],
        [7.0, 13.0],
        [9.0, 5.0],
    ]
)


class TestqSEGO(unittest.TestCase):
    acq_init = None

    def run_driver(self, batch_size, max_iter, seed=42):
        obj_config = ObjectiveConfig(objective=[branin], surrogate=SmtAutoModel)

        problem = Problem(
            obj_configs=[obj_config],
            design_space=np.array([[-5.0, 10.0], [0.0, 15.0]]),
        )

        driver = Driver(
            problem=problem,
            config=DriverConfig(max_iter=max_iter, xt_init=[XT_INIT.copy()], seed=seed),
            strategy=qSEGO,
            strategy_kwargs=dict(
                acq_init=self.acq_init,
                batch_size=batch_size,
                n_samples=64,
                n_start=2,
            ),
        )

        return driver.optimize()

    def test_qlogei_batch_size(self):
        batch_size = 3
        max_iter = 2

        state = self.run_driver(batch_size, max_iter)

        # each iteration adds batch_size samples
        self.assertEqual(len(state.dataset.samples), 6 + batch_size * max_iter)

    def test_qlogei_seed(self):
        state_1 = self.run_driver(batch_size=2, max_iter=2)
        state_2 = self.run_driver(batch_size=2, max_iter=2)

        x_1 = np.array([sample.x for sample in state_1.dataset.samples])
        x_2 = np.array([sample.x for sample in state_2.dataset.samples])

        np.testing.assert_array_equal(x_1, x_2)

    def test_qlogei_different_seeds(self):
        state_1 = self.run_driver(batch_size=2, max_iter=2, seed=1)
        state_2 = self.run_driver(batch_size=2, max_iter=2, seed=2)

        x_1 = np.array([sample.x for sample in state_1.dataset.samples])
        x_2 = np.array([sample.x for sample in state_2.dataset.samples])

        # same initial data, so only the seed can change the batches
        self.assertFalse(np.array_equal(x_1, x_2))

    def test_qlogei_no_seed(self):
        state_1 = self.run_driver(batch_size=2, max_iter=2, seed=None)
        state_2 = self.run_driver(batch_size=2, max_iter=2, seed=None)

        x_1 = np.array([sample.x for sample in state_1.dataset.samples])
        x_2 = np.array([sample.x for sample in state_2.dataset.samples])

        # without a seed, each run gives different draws
        self.assertFalse(np.array_equal(x_1, x_2))

    def test_qlogei_branin(self):
        state = self.run_driver(batch_size=3, max_iter=10)

        f_min = min(sample.obj[0] for sample in state.dataset.samples)

        # global minimum of Branin: 0.398
        self.assertLessEqual(f_min, 1.0)


    def test_qlogei_constrained(self):
        problem = Problem(
            obj_configs=[
                ObjectiveConfig(objective=[rosenbrock], surrogate=SmtAutoModel)
            ],
            design_space=np.array([[-1.5, 1.5], [-1.5, 1.5]]),
            cstr_configs=[
                ConstraintConfig(constraint=[disk], upper=0.0, surrogate=SmtAutoModel)
            ],
        )

        batch_size = 3
        max_iter = 3
        driver = Driver(
            problem=problem,
            config=DriverConfig(max_iter=max_iter, nt_init=10, seed=42),
            strategy=qSEGO,
            strategy_kwargs=dict(
                acq_init=self.acq_init,
                batch_size=batch_size,
                n_samples=64,
                n_start=2,
            ),
        )
        state = driver.optimize()

        samples = state.dataset.samples
        self.assertEqual(len(samples), 10 + batch_size * max_iter)

        # the batches stay (nearly) inside the feasible domain g <= 0
        g = np.array([sample.cstr[0] for sample in samples[10:]])
        self.assertGreaterEqual(np.mean(g <= 0.1), 0.5)

        # a feasible point exists and improves on the initial feasible best
        feasible = [s.obj[0] for s in samples if s.cstr[0] <= 0.0]
        self.assertGreater(len(feasible), 0)
        initial = [s.obj[0] for s in samples[:10] if s.cstr[0] <= 0.0]
        self.assertLessEqual(min(feasible), min(initial))


class TestqSEGOExpectedImprovement(TestqSEGO):
    # reruns every test of TestqSEGO with qEI instead of qLogEI
    acq_init = staticmethod(init_q_ei)


if __name__ == "__main__":
    unittest.main()
