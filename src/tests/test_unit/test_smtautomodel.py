import unittest

import numpy as np
import scipy.stats as stats


from smt_optim.surrogate_models.smt import SmtAutoModel


def rosenbrock(x: np.ndarray) -> np.ndarray:

    ndim = x.ndim

    if ndim == 1:
        x = x.reshape(1, -1)

    x.shape[1]

    value = (1 - x[:, 0]) ** 2 + 100 * (x[:, 1] - x[:, 0] ** 2) ** 2

    if ndim == 1:
        value = value.item()

    return value


class TestSmtAutoModel(unittest.TestCase):
    def test_seed(self):

        sampler = stats.qmc.LatinHypercube(d=2, seed=42)
        xt = sampler.random(10)

        yt = rosenbrock(xt)

        model = SmtAutoModel()
        model.train([xt], [yt.reshape(-1, 1)])

    def test_predict_covariances(self):

        sampler = stats.qmc.LatinHypercube(d=2, seed=42)
        xt = sampler.random(10)

        yt = rosenbrock(xt)

        model = SmtAutoModel()
        model.train([xt], [yt.reshape(-1, 1)])

        x = stats.qmc.LatinHypercube(d=2, seed=0).random(4)
        cov = model.predict_covariances(x)

        self.assertEqual(cov.shape, (4, 4))
        np.testing.assert_allclose(cov, cov.T)

        # the diagonal is the pointwise variance
        np.testing.assert_allclose(
            np.diag(cov).reshape(-1, 1), model.predict_variances(x)
        )

    def test_noise(self):
        xt = stats.qmc.LatinHypercube(d=2, seed=42).random(20)
        rng = np.random.default_rng(0)
        yt = (rosenbrock(xt) + rng.normal(scale=10.0, size=20)).reshape(-1, 1)

        # default: no noise
        model = SmtAutoModel()
        model.train([xt], [yt])
        self.assertFalse(model.model.options["eval_noise"])
        np.testing.assert_array_equal(model.model.optimal_noise, 0.0)

        # noise estimated with the hyperparameters
        model.train([xt], [yt], eval_noise=True, noise_bounds=[1e-6, 1.0])
        self.assertTrue(model.model.options["eval_noise"])
        self.assertGreater(model.model.optimal_noise, 1e-6)

        # noise set by the user
        model.train([xt], [yt], noise0=[0.1])
        np.testing.assert_array_equal(model.model.optimal_noise, 0.1)

        # multi-fidelity: the options reach MFK
        xt_lf = stats.qmc.LatinHypercube(d=2, seed=0).random(30)
        yt_lf = (0.5 * rosenbrock(xt_lf)).reshape(-1, 1)
        model.train([xt_lf, xt], [yt_lf, yt], eval_noise=True)
        self.assertTrue(model.model.options["eval_noise"])


if __name__ == "__main__":
    unittest.main()
