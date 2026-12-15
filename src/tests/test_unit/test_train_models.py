import unittest
from unittest import mock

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

from smt_optim.core.state import train_models
from smt_optim.surrogate_models import SmtAutoModel


class TestTrainModels(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.xt = [rng.random((30, 3))]
        self.yts = [
            [np.sin(4 * self.xt[0] @ w).reshape(-1, 1)]
            for w in (np.array([1.0, 2.0, 0.5]), np.array([0.3, -1.0, 2.0]), np.ones(3))
        ]
        self.x_pred = rng.random((10, 3))

    def train(self, n_jobs):
        models = [SmtAutoModel() for _ in self.yts]
        data = [(self.xt, yt, {"n_start": 2}) for yt in self.yts]
        return train_models(models, data, n_jobs=n_jobs)

    def test_parallel_same_as_sequential(self):
        sequential = self.train(n_jobs=1)
        parallel = self.train(n_jobs=3)

        for seq, par in zip(sequential, parallel):
            np.testing.assert_array_equal(
                seq.model.optimal_theta, par.model.optimal_theta
            )
            np.testing.assert_array_equal(
                seq.predict_values(self.x_pred), par.predict_values(self.x_pred)
            )
            np.testing.assert_array_equal(
                seq.predict_variances(self.x_pred), par.predict_variances(self.x_pred)
            )
            self.assertEqual(seq.train_counter, par.train_counter)

    def test_order_kept(self):
        # each model is trained on its own data: the models are returned in the input order
        parallel = self.train(n_jobs=3)
        for model, yt in zip(parallel, self.yts):
            np.testing.assert_allclose(
                model.predict_values(self.xt[0]), yt[0], atol=1e-3
            )


class TestBuildModels(unittest.TestCase):
    def test_objective_and_constraint_models(self):
        problem = Problem(
            obj_configs=[
                ObjectiveConfig(
                    objective=[lambda x: float(np.sum(x**2))], surrogate=SmtAutoModel
                )
            ],
            design_space=np.array([[-1.0, 1.0], [-1.0, 1.0]]),
            cstr_configs=[
                ConstraintConfig(
                    constraint=[lambda x: float(x[0] - x[1])],
                    upper=0.0,
                    surrogate=SmtAutoModel,
                )
            ],
        )
        state = State(problem)
        x = np.random.default_rng(0).uniform(-1.0, 1.0, (15, 2))
        Evaluator(problem).sample_func([x], state)
        state.scale_dataset(True)

        state.build_models(n_jobs=2)

        # the trained models are split back: the objective model predicts the objective,
        # the constraint model predicts the constraint
        data = state.scaled_dataset.export_as_dict()
        np.testing.assert_allclose(
            state.obj_models[0].predict_values(data["x"]), data["obj"], atol=1e-3
        )
        np.testing.assert_allclose(
            state.cstr_models[0].predict_values(data["x"]), data["cstr"], atol=1e-3
        )


class TestDriverNJobsTrain(unittest.TestCase):
    def test_n_jobs_train_passed_to_build_models(self):
        problem = Problem(
            obj_configs=[
                ObjectiveConfig(
                    objective=[lambda x: float(sum(x**2))], surrogate=SmtAutoModel
                )
            ],
            design_space=np.array([[-1.0, 1.0], [-1.0, 1.0]]),
        )
        driver = Driver(
            problem=problem,
            config=DriverConfig(
                max_iter=1, nt_init=5, n_jobs_train=3, results_dir=None
            ),
            strategy=MFSEGO,
        )

        with mock.patch.object(
            State, "build_models", autospec=True, side_effect=State.build_models
        ) as build_models:
            driver.optimize()

        build_models.assert_called_with(driver.state, n_jobs=3)


if __name__ == "__main__":
    unittest.main()
