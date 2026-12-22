import importlib.util
import unittest
import warnings

import numpy as np
import smt.design_space as ds
from smt.surrogate_models import MixHrcKernelType

from smt_optim.core import ObjectiveConfig, Problem, State
from smt_optim.core.driver import safe_descale
from smt_optim.subsolvers.multistart import mixvar_multistart_minimize
from smt_optim.surrogate_models.smt import SmtAutoModel
from smt_optim.utils.design_space import (
    correct_design_points,
    descale_design_points,
    get_design_space_scaling,
    has_hierarchy,
    has_mixed_vars,
    is_design_space,
    sample_hierarchical,
    scale_design_points,
)
from smt_optim.utils.initial_design import generate_initial_design

HAS_DS_EXT = importlib.util.find_spec("smt_design_space_ext") is not None


def _make_core_hierarchical_ds() -> ds.DesignSpace:
    space = ds.DesignSpace(
        [
            ds.CategoricalVariable(["A", "B"]),
            ds.FloatVariable(0.0, 10.0),
            ds.FloatVariable(-5.0, 5.0),
            ds.IntegerVariable(0, 2),
        ],
        seed=0,
    )
    space.declare_decreed_var(decreed_var=1, meta_var=0, meta_value="A")
    space.declare_decreed_var(decreed_var=2, meta_var=0, meta_value="B")
    return space


def _make_ext_hierarchical_ds():
    from smt_design_space_ext import (
        CategoricalVariable,
        ConfigSpaceDesignSpaceImpl,
        FloatVariable,
        IntegerVariable,
        OrdinalVariable,
    )

    space = ConfigSpaceDesignSpaceImpl(
        [
            CategoricalVariable(["ASGD", "Adam"]),
            FloatVariable(0.0, 1.0),
            FloatVariable(0.0, 10.0),
            IntegerVariable(1, 3),
            OrdinalVariable([25, 30, 35, 40, 45]),
        ],
        seed=0,
    )
    space.declare_decreed_var(1, 0, ["ASGD"])
    space.declare_decreed_var(2, 0, ["Adam"])
    space.add_value_constraint(0, ["Adam"], 3, [3])
    space.add_value_constraint(0, ["ASGD"], 4, [40, 45])
    return space


class _RecordingEvaluator:
    def __init__(self):
        self.received = None

    def sample_func(self, infill, state):
        self.received = infill


class _SimpleConfig:
    def __init__(self, nt_init=6, xt_init=None, seed=42):
        self.nt_init = nt_init
        self.xt_init = xt_init
        self.seed = seed


class TestHierarchicalDesignSpaceHelpers(unittest.TestCase):
    def test_detection_helpers(self):
        cont = ds.DesignSpace([ds.FloatVariable(0.0, 1.0)])
        flat_mix = ds.DesignSpace(
            [ds.FloatVariable(0.0, 1.0), ds.CategoricalVariable(["a", "b"])]
        )
        hier = _make_core_hierarchical_ds()

        self.assertTrue(is_design_space(cont))
        self.assertFalse(is_design_space(np.array([[0.0, 1.0]])))

        self.assertFalse(has_mixed_vars(cont))
        self.assertTrue(has_mixed_vars(flat_mix))
        self.assertTrue(has_mixed_vars(hier))

        self.assertFalse(has_hierarchy(cont))
        self.assertFalse(has_hierarchy(flat_mix))
        self.assertTrue(has_hierarchy(hier))

    def test_correct_and_sample_core_ds(self):
        space = _make_core_hierarchical_ds()
        x1 = sample_hierarchical(space, 10, seed=7)
        x2 = sample_hierarchical(space, 10, seed=7)
        np.testing.assert_array_equal(x1, x2)
        self.assertEqual(x1.shape, (10, 4))

        x_bad = np.array([[0.0, 12.0, 99.0, 1.0], [1.0, -3.0, 2.0, 2.0]])
        x_bad_orig = x_bad.copy()
        x_corr, is_act = correct_design_points(space, x_bad)

        np.testing.assert_array_equal(x_bad, x_bad_orig)
        self.assertEqual(space.design_variables[1].upper, 10.0)
        self.assertEqual(space.design_variables[2].upper, 5.0)
        np.testing.assert_array_equal(
            is_act, np.array([[True, True, False, True], [True, False, True, True]])
        )
        self.assertEqual(
            x_corr[0, 1], 12.0
        )  # core SMT DesignSpace does not clip floats
        self.assertEqual(x_corr[0, 2], 0.0)  # midpoint of [-5, 5]
        self.assertEqual(x_corr[1, 1], 5.0)  # midpoint of [0, 10]

    def test_safe_descale_no_warning_for_inactive_vars(self):
        space = _make_core_hierarchical_ds()
        x_step, x_factor = get_design_space_scaling(space)
        prob = Problem(
            obj_configs=[
                ObjectiveConfig(objective=[lambda x: 0.0], surrogate=SmtAutoModel)
            ],
            design_space=space,
        )
        state = State(prob)
        state.x_step = x_step
        state.x_factor = x_factor

        # x0=0 => x2 is inactive; arbitrary value 0.9 on x2 must not warn
        x_scaled = np.array([[0.0, 0.5, 0.9, 1.0]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x_out = safe_descale(x_scaled, state)

        self.assertEqual(len(caught), 0)
        self.assertEqual(x_out[0, 1], 5.0)
        self.assertEqual(x_out[0, 2], 0.0)

        # Acting variable out of bounds must still warn
        x_scaled_bad = np.array([[0.0, 1.5, 0.9, 1.0]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            safe_descale(x_scaled_bad, state)
        self.assertEqual(len(caught), 1)

    def test_initial_design_mono_and_multi_fidelity(self):
        space = _make_core_hierarchical_ds()
        obj_mono = ObjectiveConfig(objective=[lambda x: 0.0], surrogate=SmtAutoModel)
        prob_mono = Problem(obj_configs=[obj_mono], design_space=space)
        state_mono = State(prob_mono)
        ev_mono = _RecordingEvaluator()
        generate_initial_design(state_mono, ev_mono, _SimpleConfig(nt_init=6, seed=3))
        doe = ev_mono.received[0]
        self.assertEqual(doe.shape, (6, 4))
        x_corr, _ = correct_design_points(space, doe)
        np.testing.assert_allclose(doe, x_corr)

        # Multi-fidelity nested valid DoE
        obj_mf = ObjectiveConfig(
            objective=[lambda x: 0.0, lambda x: 0.0], surrogate=SmtAutoModel
        )
        prob_mf = Problem(obj_configs=[obj_mf], design_space=space, costs=[0.2, 1.0])
        state_mf = State(prob_mf)
        ev_mf = _RecordingEvaluator()
        generate_initial_design(state_mf, ev_mf, _SimpleConfig(nt_init=4, seed=3))
        self.assertEqual(ev_mf.received[0].shape, (8, 4))
        self.assertEqual(ev_mf.received[1].shape, (4, 4))
        np.testing.assert_array_equal(ev_mf.received[0][:4], ev_mf.received[1])

        # User-provided invalid xt_init is corrected with a warning
        bad_init = [np.array([[0.0, 3.0, 4.5, 1.0], [1.0, 9.0, -2.0, 0.0]])]
        ev_corr = _RecordingEvaluator()
        with self.assertWarns(UserWarning):
            generate_initial_design(
                state_mono, ev_corr, _SimpleConfig(xt_init=bad_init, seed=0)
            )
        expected, _ = correct_design_points(space, bad_init[0])
        np.testing.assert_allclose(ev_corr.received[0], expected)

    def test_smtautomodel_hierarchical_scaling_and_invariance(self):
        space = _make_core_hierarchical_ds()
        x_step, x_factor = get_design_space_scaling(space)
        xt_raw = sample_hierarchical(space, 12, seed=11)
        yt = np.where(xt_raw[:, 0] == 0, xt_raw[:, 1] ** 2, xt_raw[:, 2] ** 2).reshape(
            -1, 1
        )
        xt_scaled = scale_design_points(xt_raw, x_step, x_factor)

        for kernel in (MixHrcKernelType.ALG_KERNEL, MixHrcKernelType.ARC_KERNEL):
            model = SmtAutoModel(design_space=space, hierarchical_kernel=kernel)
            model._x_step = x_step
            model._x_factor = x_factor
            model.train([xt_scaled], [yt])

            # Interpolation on training points
            yp = model.predict_values(xt_scaled)
            np.testing.assert_allclose(yp, yt, atol=1e-6)

            # Invariance to changes in non-acting variable
            xq = xt_scaled[:1].copy()
            _, ia = correct_design_points(
                space, descale_design_points(xq, x_step, x_factor)
            )
            xq_mod = xq.copy()
            for j in range(xq.shape[1]):
                if not ia[0, j]:
                    xq_mod[0, j] = 0.99
            np.testing.assert_allclose(
                model.predict_values(xq), model.predict_values(xq_mod), atol=1e-12
            )
            np.testing.assert_allclose(
                model.predict_variances(xq), model.predict_variances(xq_mod), atol=1e-12
            )

    def test_mixvar_multistart_respects_hierarchy_and_constraints(self):
        space = _make_core_hierarchical_ds()
        x_step, x_factor = get_design_space_scaling(space)

        def obj(x):
            # Minimum at x0=0, x1=0.7 (scaled), or x0=1, x2=0.2 (scaled)
            return (x[1] - 0.7) ** 2 if x[0] == 0 else (x[2] - 0.2) ** 2 + 0.5

        cstrs = [{"type": "ineq", "fun": lambda x: 0.6 - x[1] if x[0] == 0 else 1.0}]

        res = mixvar_multistart_minimize(
            obj,
            design_space=space,
            constraints=cstrs,
            n_start=6,
            n_large=40,
            method="Cobyla",
            seed=42,
            x_step=x_step,
            x_factor=x_factor,
        )

        # multi_x0 must not be mutated into multi_x
        self.assertFalse(np.allclose(res.multi_x0, res.multi_x))
        # Discrete / meta vars must remain unchanged per start
        np.testing.assert_array_equal(res.multi_x0[:, [0, 3]], res.multi_x[:, [0, 3]])
        # Best feasible candidate should satisfy constraint and be near x1=0.6
        self.assertGreaterEqual(cstrs[0]["fun"](res.x), -1e-4)
        self.assertAlmostEqual(res.x[0], 0.0)
        self.assertLessEqual(res.x[1], 0.6 + 1e-4)
        self.assertAlmostEqual(
            res.multi_rscv[np.argmin(res.multi_f + 1e6 * res.multi_rscv)], 0.0, places=4
        )

    @unittest.skipUnless(HAS_DS_EXT, "smt_design_space_ext not installed")
    def test_configspace_ext_helpers_and_reproducibility(self):
        space = _make_ext_hierarchical_ds()
        self.assertTrue(is_design_space(space))
        self.assertTrue(has_hierarchy(space))

        x1 = sample_hierarchical(space, 12, seed=123)
        x2 = sample_hierarchical(space, 12, seed=123)
        np.testing.assert_array_equal(x1, x2)

        # No valid sample may violate value constraints
        for row in x1:
            if row[0] == 1:  # Adam
                self.assertNotEqual(row[3], 3)
            else:  # ASGD
                self.assertNotIn(row[4], (3, 4))

        # Out-of-bounds continuous input must not mutate FloatVariable bounds
        x_bad = np.array([[1.0, 0.5, 99.0, 3.0, 4.0]])
        x_corr, ia = correct_design_points(space, x_bad)
        self.assertEqual(space.design_variables[2].upper, 10.0)
        self.assertFalse(ia[0, 1])
        self.assertTrue(ia[0, 2])
        self.assertNotEqual(x_corr[0, 3], 3.0)

        # Valid rows with IntegerVariable + value constraint must stay unchanged
        x_valid = np.array([[1.0, 0.5, 7.79, 2.0, 1.0]])
        x_corr_valid, ia_valid = correct_design_points(space, x_valid)
        np.testing.assert_allclose(x_corr_valid, x_valid)
        np.testing.assert_array_equal(
            ia_valid, np.array([[True, False, True, True, True]])
        )

    def test_mixvar_multistart_active_equality_constraint_tolerance(self):
        # Regression test: an optimal point on an active equality constraint
        # (violation <= sqrt(tol)) must not lose to a worse point with rscv == 0.
        space = ds.DesignSpace(
            [ds.FloatVariable(0.0, 1.0), ds.CategoricalVariable(["a", "b"])]
        )

        def obj(x):
            return (x[0] - 0.1) ** 2 + (1.0 if x[1] == 1 else 0.0)

        # At x1 == 0, the equality residual is floored at 1e-9 (<= sqrt(tol));
        # at x1 == 1, it reaches 0.0 at x0 = 0.5 but the objective is +1.0 worse.
        cstrs = [
            {
                "type": "eq",
                "fun": lambda x: (x[0] - 0.5) ** 2 + (1e-9 if x[1] == 0 else 0.0),
            }
        ]

        for method in ("Cobyla", "SLSQP"):
            res = mixvar_multistart_minimize(
                obj,
                design_space=space,
                constraints=cstrs,
                n_start=10,
                n_large=60,
                method=method,
                seed=42,
            )
            self.assertEqual(int(res.x[1]), 0)
            self.assertAlmostEqual(res.x[0], 0.5, places=2)
            self.assertLess(res.fun, 0.25)

    def test_unsupported_hierarchical_models_and_strategies(self):
        from smt_optim.acquisition_strategies import BiSEGO, VFPI
        from smt_optim.surrogate_models.smt import SmtGPX, SmtMFCK

        space = _make_core_hierarchical_ds()
        with self.assertRaises(ValueError):
            SmtGPX(design_space=space)
        with self.assertRaises(ValueError):
            SmtMFCK(design_space=space)

        prob = Problem(
            obj_configs=[
                ObjectiveConfig(objective=[lambda x: 0.0], surrogate=SmtAutoModel)
            ],
            design_space=space,
        )
        state = State(prob)
        with self.assertRaises(ValueError):
            VFPI(state)

        bi_prob = Problem(
            obj_configs=[
                ObjectiveConfig(objective=[lambda x: 0.0], surrogate=SmtAutoModel),
                ObjectiveConfig(objective=[lambda x: 0.0], surrogate=SmtAutoModel),
            ],
            design_space=space,
        )
        with self.assertRaises(ValueError):
            BiSEGO(State(bi_prob))

        model = SmtAutoModel(design_space=space)
        with self.assertRaises(NotImplementedError):
            model.predict_covariances(np.array([[0.0, 0.5, 0.5, 0.0]]))

    @unittest.skipUnless(HAS_DS_EXT, "smt_design_space_ext not installed")
    def test_adsg_ext_helpers_and_reproducibility(self):
        import smt_design_space_ext as ds_ext

        if not ds_ext.HAS_ADSG:
            self.skipTest("adsg_core not installed")

        space = ds_ext.AdsgDesignSpaceImpl(
            design_variables=[
                ds_ext.CategoricalVariable(["ASGD", "Adam"]),
                ds_ext.OrdinalVariable([25, 30, 35, 40, 45]),
                ds_ext.FloatVariable(0.0, 1.0),
                ds_ext.FloatVariable(0.0, 10.0),
            ],
            seed=0,
        )
        space.declare_decreed_var(2, 0, ["ASGD"])
        space.declare_decreed_var(3, 0, ["Adam"])
        space.add_value_constraint(0, ["ASGD"], 1, [40, 45])

        self.assertTrue(is_design_space(space))
        self.assertTrue(has_hierarchy(space))

        x1 = sample_hierarchical(space, 10, seed=5)
        x2 = sample_hierarchical(space, 10, seed=5)
        np.testing.assert_array_equal(x1, x2)
        for row in x1:
            if row[0] == 0:
                self.assertNotIn(row[1], (3, 4))

        # ASGD (0) with forbidden units index 4 ("45") and inactive var 3
        x_bad = np.array([[0.0, 4.0, 0.4, 9.0]])
        x_corr, ia = correct_design_points(space, x_bad)
        self.assertTrue(ia[0, 2])
        self.assertFalse(ia[0, 3])
        self.assertNotIn(x_corr[0, 1], (3.0, 4.0))

    @unittest.skipUnless(HAS_DS_EXT, "smt_design_space_ext not installed")
    def test_batch_strategies_reject_pure_float_hierarchical_space(self):
        from smt_design_space_ext import ConfigSpaceDesignSpaceImpl, FloatVariable

        from smt_optim.acquisition_strategies import qLogEI, qPGP
        from smt_optim.utils.multi_obj import PymooStateWrapper

        space = ConfigSpaceDesignSpaceImpl(
            [FloatVariable(0.0, 10.0), FloatVariable(0.0, 10.0)], seed=0
        )
        space.add_value_constraint(0, "<", 1, ">")
        self.assertTrue(space.is_all_cont)
        self.assertTrue(has_hierarchy(space))

        prob = Problem(
            obj_configs=[
                ObjectiveConfig(objective=[lambda x: 0.0], surrogate=SmtAutoModel)
            ],
            design_space=space,
        )
        state = State(prob)

        with self.assertRaises(ValueError):
            PymooStateWrapper(state, scaled=True, train=False)
        with self.assertRaises(ValueError):
            qPGP(state, acq_init_1=lambda s: None, acq_init_2=lambda s: None)
        with self.assertRaises(Exception):
            qLogEI(state).validate_config(state)


if __name__ == "__main__":
    unittest.main()
