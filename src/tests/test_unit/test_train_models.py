import unittest

import numpy as np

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


if __name__ == "__main__":
    unittest.main()
