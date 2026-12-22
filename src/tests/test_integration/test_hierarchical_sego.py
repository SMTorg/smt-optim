import importlib.util
import unittest

import numpy as np
from smt.problems import HierarchicalGoldstein

from smt_optim import minimize
from smt_optim.acquisition_strategies import MOSEGO, SEGO
from smt_optim.core import (
    ConstraintConfig,
    Driver,
    DriverConfig,
    ObjectiveConfig,
    Problem,
)
from smt_optim.surrogate_models.smt import SmtAutoModel
from smt_optim.utils.design_space import correct_design_points

HAS_DS_EXT = importlib.util.find_spec("smt_design_space_ext") is not None


class TestHierarchicalSEGO(unittest.TestCase):
    def test_hierarchical_goldstein_sego(self):
        prob = HierarchicalGoldstein()
        ds = prob.design_space
        invalid_count = 0

        def obj(x):
            nonlocal invalid_count
            x_arr = np.atleast_2d(x)
            x_corr, _ = correct_design_points(ds, x_arr)
            if not np.allclose(x_arr, x_corr, atol=1e-8):
                invalid_count += 1
            return float(prob(x_arr).item())

        state = minimize(
            [obj],
            design_space=ds,
            method="sego",
            max_iter=3,
            verbose=False,
            driver_kwargs={"nt_init": 12, "seed": 42},
            strategy_kwargs={"n_start": 4},
        )

        self.assertEqual(invalid_count, 0)
        self.assertEqual(len(state.dataset.samples), 15)
        self.assertTrue(np.isfinite(state.get_best_sample().obj[0]))

    def test_hierarchical_goldstein_multifidelity_mfsego(self):
        prob = HierarchicalGoldstein()
        ds = prob.design_space
        invalid_count = 0

        def hf(x):
            nonlocal invalid_count
            x_arr = np.atleast_2d(x)
            x_corr, _ = correct_design_points(ds, x_arr)
            if not np.allclose(x_arr, x_corr, atol=1e-8):
                invalid_count += 1
            return float(prob(x_arr).item())

        def lf(x):
            return 0.9 * hf(x) + 1.0

        state = minimize(
            [lf, hf],
            design_space=ds,
            method="mfsego",
            costs=[0.2, 1.0],
            max_iter=2,
            verbose=False,
            driver_kwargs={"nt_init": 8, "seed": 7},
            strategy_kwargs={"n_start": 3},
        )

        self.assertEqual(invalid_count, 0)
        self.assertGreater(state.dataset.num_samples[0], 16)
        self.assertGreaterEqual(state.dataset.num_samples[1], 8)

    @unittest.skipUnless(HAS_DS_EXT, "smt_design_space_ext not installed")
    def test_configspace_mlp_like_constrained_sego(self):
        from smt_design_space_ext import (
            CategoricalVariable,
            ConfigSpaceDesignSpaceImpl,
            FloatVariable,
            IntegerVariable,
            OrdinalVariable,
        )

        # ASGD (0) vs Adam (1) with decreed hyperparameters and value constraints
        ds = ConfigSpaceDesignSpaceImpl(
            [
                FloatVariable(0.0, 1.0),  # learning_rate
                CategoricalVariable(["ASGD", "Adam"]),  # optimizer
                FloatVariable(0.0, 1.0),  # decay (ASGD)
                FloatVariable(0.0, 1.0),  # beta1 (Adam)
                IntegerVariable(1, 3),  # layers
                OrdinalVariable([25, 30, 35, 40, 45]),  # units
            ],
            seed=42,
        )
        ds.declare_decreed_var(2, 1, ["ASGD"])
        ds.declare_decreed_var(3, 1, ["Adam"])
        ds.add_value_constraint(1, ["Adam"], 4, [3])
        ds.add_value_constraint(1, ["ASGD"], 5, [40, 45])

        invalid_count = 0

        def check_valid(x):
            nonlocal invalid_count
            if x[1] == 1 and x[4] == 3:
                invalid_count += 1
            if x[1] == 0 and x[5] in (3, 4):
                invalid_count += 1
            x_corr, _ = correct_design_points(ds, x)
            if not np.allclose(np.atleast_2d(x), x_corr, atol=1e-8):
                invalid_count += 1

        def obj(x):
            check_valid(x)
            loss = (x[0] - 0.2) ** 2 + 0.1 * abs(x[4] - 2)
            if x[1] == 0:
                loss += 0.3 + (x[2] - 0.5) ** 2
            else:
                loss += (x[3] - 0.9) ** 2
            return float(loss)

        def cstr(x):
            return float(x[0] - 0.8)

        problem = Problem(
            obj_configs=[ObjectiveConfig(objective=[obj], surrogate=SmtAutoModel)],
            cstr_configs=[
                ConstraintConfig(constraint=[cstr], upper=0.0, surrogate=SmtAutoModel)
            ],
            design_space=ds,
        )
        config = DriverConfig(max_iter=3, nt_init=10, seed=42)
        driver = Driver(problem, config, SEGO, strategy_kwargs={"n_start": 4})
        state = driver.optimize()

        self.assertEqual(invalid_count, 0)
        self.assertEqual(len(state.dataset.samples), 13)
        self.assertEqual(ds.design_variables[0].upper, 1.0)

    @unittest.skipUnless(HAS_DS_EXT, "smt_design_space_ext not installed")
    def test_configspace_order_constraint_sego(self):
        from smt_design_space_ext import ConfigSpaceDesignSpaceImpl, FloatVariable

        ds = ConfigSpaceDesignSpaceImpl(
            [FloatVariable(0.0, 10.0), FloatVariable(0.0, 10.0)], seed=0
        )
        ds.add_value_constraint(0, "<", 1, ">")
        invalid_count = 0

        def obj(x):
            nonlocal invalid_count
            if x[0] < x[1] - 1e-8:
                invalid_count += 1
            return float((x[0] - 3.0) ** 2 + (x[1] - 5.0) ** 2)

        state = minimize(
            [obj],
            design_space=ds,
            method="sego",
            max_iter=2,
            verbose=False,
            driver_kwargs={"nt_init": 6, "seed": 0},
            strategy_kwargs={"n_start": 3},
        )

        self.assertEqual(invalid_count, 0)
        self.assertEqual(len(state.dataset.samples), 8)

    @unittest.skipUnless(HAS_DS_EXT, "smt_design_space_ext not installed")
    def test_adsg_hierarchical_sego(self):
        import smt_design_space_ext as ds_ext

        if not ds_ext.HAS_ADSG:
            self.skipTest("adsg_core not installed")

        ds = ds_ext.AdsgDesignSpaceImpl(
            design_variables=[
                ds_ext.CategoricalVariable(["ASGD", "Adam"]),
                ds_ext.FloatVariable(0.0, 1.0),
                ds_ext.FloatVariable(0.0, 10.0),
                ds_ext.OrdinalVariable([25, 30, 35, 40, 45]),
            ],
            seed=0,
        )
        ds.declare_decreed_var(1, 0, ["ASGD"])
        ds.declare_decreed_var(2, 0, ["Adam"])
        ds.add_value_constraint(0, ["ASGD"], 3, [40, 45])
        invalid_count = 0

        def obj(x):
            nonlocal invalid_count
            x_corr, _ = correct_design_points(ds, x)
            if not np.allclose(np.atleast_2d(x), x_corr, atol=1e-8):
                invalid_count += 1
            return float(np.sum(np.asarray(x) ** 2))

        problem = Problem(
            obj_configs=[ObjectiveConfig(objective=[obj], surrogate=SmtAutoModel)],
            cstr_configs=[
                ConstraintConfig(
                    constraint=[lambda x: float(x[2] - 0.9)],
                    upper=0.0,
                    surrogate=SmtAutoModel,
                )
            ],
            design_space=ds,
        )
        driver = Driver(
            problem,
            DriverConfig(max_iter=2, nt_init=8, seed=0),
            SEGO,
            strategy_kwargs={"n_start": 3},
        )
        state = driver.optimize()

        self.assertEqual(invalid_count, 0)
        self.assertEqual(len(state.dataset.samples), 10)

    @unittest.skipUnless(HAS_DS_EXT, "smt_design_space_ext not installed")
    def test_configspace_hierarchical_mosego(self):
        from smt_design_space_ext import (
            CategoricalVariable,
            ConfigSpaceDesignSpaceImpl,
            FloatVariable,
        )

        ds = ConfigSpaceDesignSpaceImpl(
            [
                CategoricalVariable(["A", "B"]),
                FloatVariable(0.0, 2.0),
                FloatVariable(0.0, 2.0),
            ],
            seed=0,
        )
        ds.declare_decreed_var(1, 0, ["A"])
        ds.declare_decreed_var(2, 0, ["B"])

        invalid_count = 0

        def f1(x):
            nonlocal invalid_count
            x_corr, _ = correct_design_points(ds, x)
            if not np.allclose(np.atleast_2d(x), x_corr, atol=1e-8):
                invalid_count += 1
            return float(x[1] ** 2 if x[0] == 0 else x[2] ** 2 + 0.2)

        def f2(x):
            return float((x[1] - 1.5) ** 2 if x[0] == 0 else (x[2] - 1.0) ** 2)

        problem = Problem(
            obj_configs=[
                ObjectiveConfig(objective=[f1], surrogate=SmtAutoModel),
                ObjectiveConfig(objective=[f2], surrogate=SmtAutoModel),
            ],
            design_space=ds,
        )
        config = DriverConfig(max_iter=2, nt_init=8, seed=1)
        driver = Driver(problem, config, MOSEGO, strategy_kwargs={"n_start": 3})
        state = driver.optimize()

        self.assertEqual(invalid_count, 0)
        self.assertEqual(len(state.dataset.samples), 10)


if __name__ == "__main__":
    unittest.main()
