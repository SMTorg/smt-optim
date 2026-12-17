import unittest

import numpy as np

from smt_optim.core import Problem
from smt_optim.core import ObjectiveConfig, ConstraintConfig, DriverConfig, Driver
from smt_optim.core.state import State

from smt_optim.surrogate_models.smt import SmtAutoModel

from smt_optim.acquisition_strategies import SEGO


def rosenbrock(x: np.ndarray) -> np.ndarray:

    ndim = x.ndim

    if ndim == 1:
        x = x.reshape(1, -1)

    x.shape[1]
    A = 10

    def temp(x):
        return x**2 - A * np.cos(2 * np.pi * x)

    np.vectorize(temp)
    value = (1 - x[:, 0]) ** 2 + 100 * (x[:, 1] - x[:, 0] ** 2) ** 2

    if ndim == 1:
        value = value.item()

    return value


def disk(x: np.ndarray) -> np.ndarray:

    ndim = x.ndim

    if ndim == 1:
        x = x.reshape(1, -1)

    value = x[:, 0] ** 2 + x[:, 1] ** 2 - 1

    if ndim == 1:
        value = value.item()

    return value


class TestOptimization(unittest.TestCase):
    def test_sego_2d_1c(self):

        bounds = np.array(
            [
                [-1.5, 1.5],
                [-1.5, 1.5],
            ]
        )

        obj_config = ObjectiveConfig(
            objective=[rosenbrock],
            surrogate=SmtAutoModel,
        )

        cstr_config = ConstraintConfig(
            constraint=[disk],
            upper=0.0,
            surrogate=SmtAutoModel,
        )

        problem = Problem(
            obj_configs=[obj_config],
            cstr_configs=[cstr_config],
            design_space=bounds,
        )

        opt_config = DriverConfig(
            max_iter=10,
            seed=42,
        )

        optimizer = Driver(
            problem=problem,
            config=opt_config,
            strategy=SEGO,
        )

        state = optimizer.optimize()

        y_data = np.empty(len(state.dataset.samples))
        c_data = np.empty(len(state.dataset.samples))
        for i, sample in enumerate(state.dataset.samples):
            y_data[i] = sample.obj[0]
            c_data[i] = sample.cstr[0]

        feasible = c_data <= 0

        bo_fmin = y_data[feasible].min()

        self.assertLessEqual(bo_fmin, 0.5)

    # def test_sego_2d_2c(self):
    #     pass

    def test_sego_validate_config(self):
        def build(num_obj=1, num_fidelity=1, constrained=False):
            problem = Problem(
                obj_configs=[
                    ObjectiveConfig(
                        objective=[rosenbrock] * num_fidelity, surrogate=SmtAutoModel
                    )
                    for _ in range(num_obj)
                ],
                design_space=np.array([[-1.5, 1.5], [-1.5, 1.5]]),
                cstr_configs=(
                    [
                        ConstraintConfig(
                            constraint=[disk] * num_fidelity,
                            upper=0.0,
                            surrogate=SmtAutoModel,
                        )
                    ]
                    if constrained
                    else []
                ),
                costs=[1.0] * num_fidelity,
            )
            return State(problem)

        invalid = [
            (build(num_obj=2), dict(), ValueError),
            (build(), dict(acq_init="not callable"), TypeError),
            (build(), dict(n_start=0), ValueError),
            (build(), dict(n_start=2.5), ValueError),
            (build(), dict(fidelity_crit="unknown"), ValueError),
            (build(num_fidelity=2), dict(fidelity_crit="cstr-only"), ValueError),
            (build(), dict(var_red_corr="unknown"), ValueError),
            (build(), dict(relax_constraints=-1.0), ValueError),
            (build(), dict(sp_tol=0.0), ValueError),
            (build(num_fidelity=2), dict(cr_override=[1.0]), ValueError),
            (build(num_fidelity=2), dict(cr_override=np.ones((2, 1))), ValueError),
            (build(num_fidelity=2), dict(cr_override=10.0), TypeError),
            (build(constrained=True), dict(sp_method="L-BFGS-B"), ValueError),
        ]

        for state, kwargs, error in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(error):
                    SEGO(state, **kwargs)

        # valid configurations
        SEGO(build())
        SEGO(build(), n_start=5, var_red_corr="max")
        SEGO(build(constrained=True), sp_method="slsqp", relax_constraints=0.5)
        SEGO(build(num_fidelity=2), cr_override=[1.0, 10.0])
        SEGO(build(num_fidelity=2), cr_override=np.array([1.0, 10.0]))
        SEGO(build(num_fidelity=2, constrained=True), fidelity_crit="cstr-only")


if __name__ == "__main__":
    unittest.main()
