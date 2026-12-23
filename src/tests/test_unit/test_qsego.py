import unittest
import numpy as np
from scipy import stats

from smt_optim.core import ConstraintConfig, ObjectiveConfig, Problem
from smt_optim.core.state import State
from smt_optim.surrogate_models.smt import SmtAutoModel
from smt_optim.acquisition_functions import (
    expected_improvement,
    init_q_log_ei,
    log_ei,
    q_expected_improvement,
    q_log_ei,
)
from smt_optim.acquisition_strategies import qSEGO


def normal_samples(batch_size, n_samples=2**14, seed=0):
    sampler = stats.qmc.LatinHypercube(d=batch_size, seed=seed)
    return stats.norm.ppf(sampler.random(n_samples))


class TestQLogExpectedImprovement(unittest.TestCase):
    def test_q_log_ei(self):

        mu = np.array([[1.0], [1.0]])
        cov = np.array([[1.0, 0.2], [0.2, 1.0]])
        f_min = 0.5
        z = normal_samples(2)

        value = q_log_ei(mu, cov, f_min, z)

        # test output type
        self.assertIsInstance(value, float)

        # test that the same samples give the same value
        self.assertEqual(value, q_log_ei(mu, cov, f_min, z))

    def test_q_log_ei_corresponds_to_log_ei(self):

        mu = np.array([[1.0]])
        cov = np.array([[1.0]])
        f_min = 0.5
        single = q_log_ei(mu, cov, f_min, normal_samples(1))

        # with one point, q_log_ei corresponds to log_ei
        self.assertAlmostEqual(single, log_ei(1.0, 1.0, f_min), delta=1e-3)

        # two identical points are worth one point
        mu = np.array([[1.0], [1.0]])
        cov = np.array([[1.0, 1.0], [1.0, 1.0]])
        self.assertAlmostEqual(
            q_log_ei(mu, cov, f_min, normal_samples(2)), single, delta=0.01
        )

    def test_q_log_ei_no_uncertainty(self):

        mu = np.array([[-1.5], [-0.5]])
        cov = np.zeros((2, 2))
        f_min = 0.5

        # the best point improves on f_min by 2
        value = q_log_ei(mu, cov, f_min, normal_samples(2))
        self.assertAlmostEqual(value, np.log(2.0), delta=1e-3)

    def test_q_log_ei_correlation(self):

        mu = np.array([[1.0], [1.0]])
        f_min = 0.5
        z = normal_samples(2)

        correlated = np.array([[1.0, 0.9], [0.9, 1.0]])
        uncorrelated = np.array([[1.0, 0.0], [0.0, 1.0]])

        # less correlated points have a higher value
        self.assertGreater(
            q_log_ei(mu, uncorrelated, f_min, z), q_log_ei(mu, correlated, f_min, z)
        )

    def test_q_log_ei_no_improvement(self):

        cov = np.zeros((2, 2))
        f_min = 0.5
        z = normal_samples(2)

        far = q_log_ei(np.array([[100.0], [100.0]]), cov, f_min, z)
        farther = q_log_ei(np.array([[101.0], [101.0]]), cov, f_min, z)

        # the value stays finite and can still rank the batches
        self.assertTrue(np.isfinite(far))
        self.assertGreater(far, farther)


class TestQExpectedImprovement(unittest.TestCase):
    def test_q_expected_improvement(self):

        mu = np.array([[1.0], [1.0]])
        cov = np.array([[1.0, 0.2], [0.2, 1.0]])
        f_min = 0.5
        z = normal_samples(2)

        value = q_expected_improvement(mu, cov, f_min, z)

        # test output type
        self.assertIsInstance(value, float)

        # test that the same samples give the same value
        self.assertEqual(value, q_expected_improvement(mu, cov, f_min, z))

    def test_q_expected_improvement_corresponds_to_expected_improvement(self):

        mu = np.array([[1.0]])
        cov = np.array([[1.0]])
        f_min = 0.5
        single = q_expected_improvement(mu, cov, f_min, normal_samples(1))

        # with one point, qEI corresponds to EI
        self.assertAlmostEqual(
            single, expected_improvement(1.0, 1.0, f_min), delta=1e-3
        )

        # two identical points are worth one point
        mu = np.array([[1.0], [1.0]])
        cov = np.array([[1.0, 1.0], [1.0, 1.0]])
        self.assertAlmostEqual(
            q_expected_improvement(mu, cov, f_min, normal_samples(2)),
            single,
            delta=0.01,
        )

    def test_q_expected_improvement_no_uncertainty(self):

        mu = np.array([[-1.5], [-0.5]])
        cov = np.zeros((2, 2))
        f_min = 0.5

        # the best point improves on f_min by 2
        value = q_expected_improvement(mu, cov, f_min, normal_samples(2))
        self.assertAlmostEqual(value, 2.0, delta=1e-3)

    def test_q_expected_improvement_correlation(self):

        mu = np.array([[1.0], [1.0]])
        f_min = 0.5
        z = normal_samples(2)

        correlated = np.array([[1.0, 0.9], [0.9, 1.0]])
        uncorrelated = np.array([[1.0, 0.0], [0.0, 1.0]])

        # less correlated points have a higher value
        self.assertGreater(
            q_expected_improvement(mu, uncorrelated, f_min, z),
            q_expected_improvement(mu, correlated, f_min, z),
        )

    def test_q_expected_improvement_no_improvement(self):

        cov = np.zeros((2, 2))
        f_min = 0.5
        z = normal_samples(2)

        # no scenario improves, so the value is exactly zero (no gradient signal)
        value = q_expected_improvement(np.array([[100.0], [100.0]]), cov, f_min, z)
        self.assertEqual(value, 0.0)


class DummyModel:
    def predict_values(self, x):
        pass

    def predict_covariances(self, x):
        pass


class DummyModelNoCovariances:
    def predict_values(self, x):
        pass


def sphere(x):
    return float(np.sum(x**2))


def build_state(num_obj=1, num_fidelity=1, model=None):
    obj_configs = [
        ObjectiveConfig(objective=[sphere] * num_fidelity, surrogate=SmtAutoModel)
        for _ in range(num_obj)
    ]
    problem = Problem(
        obj_configs=obj_configs,
        design_space=np.array([[0.0, 1.0], [0.0, 1.0]]),
        costs=[1.0] * num_fidelity,
    )
    state = State(problem)
    state.obj_models = [model]
    return state


class TestQSEGOValidateConfig(unittest.TestCase):
    def test_valid_config(self):
        state = build_state(model=DummyModel())
        qSEGO(state).validate_config(state)

    def test_multi_objective(self):
        state = build_state(num_obj=2, model=DummyModel())
        with self.assertRaisesRegex(Exception, "Multi-objective"):
            qSEGO(state).validate_config(state)

    def test_multi_fidelity(self):
        state = build_state(num_fidelity=2, model=DummyModel())
        with self.assertRaisesRegex(Exception, "Multi-fidelity"):
            qSEGO(state).validate_config(state)

    def test_missing_covariances(self):
        state = build_state(model=DummyModelNoCovariances())
        with self.assertRaises(TypeError):
            qSEGO(state).validate_config(state)

    def test_invalid_options(self):
        invalid_options = [
            dict(batch_size=0),
            dict(batch_size=-1),
            dict(batch_size=1.5),
            dict(n_samples=0),
            dict(n_samples=-5),
            dict(n_start=0),
            dict(n_start=2.5),
            dict(sp_tol=0.0),
            dict(sp_tol=-1e-3),
            dict(sp_tol=float("nan")),
            dict(relax_constraints=-1.0),
        ]
        for options in invalid_options:
            with self.subTest(**options):
                state = build_state(model=DummyModel())
                with self.assertRaises(ValueError):
                    qSEGO(state, **options)

    def test_default_acquisition_is_log_version(self):
        state = build_state(model=DummyModel())
        self.assertIs(qSEGO(state).acq_init, init_q_log_ei)
        self.assertIs(qSEGO(state, acq_init=None).acq_init, init_q_log_ei)


class StubConstraintModel:
    # g(x) = x_0 + x_1 - 1
    def predict_values(self, x):
        x = np.atleast_2d(x)
        return (x[:, 0] + x[:, 1] - 1.0).reshape(-1, 1)

    def predict_variances(self, x):
        return np.full((np.atleast_2d(x).shape[0], 1), 0.25)


def build_constrained_state(lower=None, upper=None):
    problem = Problem(
        obj_configs=[ObjectiveConfig(objective=[sphere], surrogate=SmtAutoModel)],
        design_space=np.array([[0.0, 1.0], [0.0, 1.0]]),
        cstr_configs=[
            ConstraintConfig(
                constraint=[sphere], lower=lower, upper=upper, surrogate=SmtAutoModel
            )
        ],
    )
    state = State(problem)
    state.obj_models = [DummyModel()]
    state.cstr_models = [StubConstraintModel()]
    state.cstr_equal = np.full(1, np.nan)
    state.cstr_lower = np.full(1, np.nan if lower is None else lower)
    state.cstr_upper = np.full(1, np.nan if upper is None else upper)
    return state


class TestQSEGOBatchConstraints(unittest.TestCase):
    batch = np.array([[0.2, 0.3], [0.9, 0.8], [0.5, 0.5]])

    def test_upper_constraint_is_replicated_on_every_point(self):
        state = build_constrained_state(upper=0.0)
        cstr = qSEGO(state, batch_size=3).build_scipy_constraints(state)

        self.assertEqual(len(cstr), 3)
        self.assertTrue(all(c["type"] == "ineq" for c in cstr))

        # ineq constraints are satisfied when positive: upper - g(x_i)
        g = self.batch.sum(axis=1) - 1.0
        values = [c["fun"](self.batch.ravel()) for c in cstr]
        np.testing.assert_allclose(values, 0.0 - g)

    def test_lower_and_upper_constraints_are_replicated(self):
        state = build_constrained_state(lower=-0.5, upper=0.0)
        cstr = qSEGO(state, batch_size=3).build_scipy_constraints(state)

        # one lower and one upper constraint for each point of the batch
        self.assertEqual(len(cstr), 6)

        g = self.batch.sum(axis=1) - 1.0
        values = np.array([c["fun"](self.batch.ravel()) for c in cstr])
        np.testing.assert_allclose(values[:3], g + 0.5)
        np.testing.assert_allclose(values[3:], 0.0 - g)

    def test_each_constraint_only_depends_on_its_point(self):
        state = build_constrained_state(upper=0.0)
        cstr = qSEGO(state, batch_size=3).build_scipy_constraints(state)

        # moving the second point only changes the constraint of the second point
        moved = self.batch.copy()
        moved[1] = [0.0, 0.0]
        before = np.array([c["fun"](self.batch.ravel()) for c in cstr])
        after = np.array([c["fun"](moved.ravel()) for c in cstr])

        np.testing.assert_allclose(before[[0, 2]], after[[0, 2]])
        self.assertNotAlmostEqual(before[1], after[1])

    def test_relaxed_constraints_are_replicated(self):
        state = build_constrained_state(upper=0.0)
        strategy = qSEGO(state, batch_size=2, relax_constraints=2.0)
        cstr = strategy.build_scipy_constraints(state)

        self.assertEqual(len(cstr), 2)

        # relaxed upper constraint: upper - (g - relax * std), with std = 0.5
        g = self.batch[:2].sum(axis=1) - 1.0
        values = [c["fun"](self.batch[:2].ravel()) for c in cstr]
        np.testing.assert_allclose(values, 0.0 - (g - 2.0 * 0.5))

    def test_get_location_satisfies_constraints_on_every_point(self):
        state = build_constrained_state(upper=0.0)

        # the acquisition pulls every point towards (0.9, 0.9), which is infeasible
        def acq_init(state, batch_size, n_samples=512, rng=None):
            return lambda batch: -float(np.sum((batch - 0.9) ** 2))

        strategy = qSEGO(state, acq_init=acq_init, batch_size=3, n_start=3)
        batch = strategy.get_location(state, seed=0)

        self.assertEqual(batch.shape, (3, 2))
        self.assertTrue(np.all(batch.sum(axis=1) <= 1.0 + 1e-6))

        # the constraint is active for every point of the batch
        np.testing.assert_allclose(batch.sum(axis=1), 1.0, atol=1e-4)


class TestQSEGOSeed(unittest.TestCase):
    @staticmethod
    def seeded_acq_init(state, batch_size, n_samples=512, rng=None):
        # the optimum of the returned function is drawn from `rng`
        target = np.random.default_rng(rng).uniform(0.1, 0.9, size=(batch_size, 2))
        return lambda batch: -float(np.sum((batch - target) ** 2))

    def get_batch(self, seed):
        state = build_state(model=DummyModel())
        strategy = qSEGO(
            state,
            acq_init=self.seeded_acq_init,
            batch_size=2,
            n_start=2,
        )
        return strategy.get_location(state, seed=seed)

    def test_same_seed_is_reproducible(self):
        np.testing.assert_array_equal(self.get_batch(seed=3), self.get_batch(seed=3))

    def test_different_seeds_give_different_batches(self):
        self.assertFalse(np.allclose(self.get_batch(seed=3), self.get_batch(seed=4)))

    def test_no_seed_gives_different_batches(self):
        self.assertFalse(
            np.allclose(self.get_batch(seed=None), self.get_batch(seed=None))
        )


if __name__ == "__main__":
    unittest.main()
