from time import perf_counter

import numpy as np
from scipy import stats
import smt.design_space as ds

from smt_optim.acquisition_functions import BatchAcqInit, init_q_log_ei
from smt_optim.core.state import State
from smt_optim.subsolvers import multistart_minimize

from smt_optim.acquisition_strategies.sego import SEGO, CONSTRAINED_SP_METHODS


class qSEGO(SEGO):
    """
    qSEGO batch acquisition strategy.

    At each iteration, all the points of the batch are optimized jointly with a multistart
    optimization of a batch acquisition function (qLogEI by default). The constraints are
    enforced on every point of the batch, with the same handling as `SEGO`.

    Only mono-objective, mono-fidelity and continuous problems are supported.

    Parameters
    ----------
    state : State
        Optimization state containing surrogate models, data, and problem definition.

    Other Parameters
    ----------------
    acq_init: BatchAcqInit, optional
        Initializer `acq_init(state, batch_size, n_samples, rng)` returning a function of a batch
        of shape (batch_size, num_dim) that gives the value to maximize. Default is
        `init_q_log_ei`; `init_q_ei` is also available.
    batch_size: int, optional
        Number of infill points per iteration. Default is 3.
    n_samples: int, optional
        Number of scenarios passed to `acq_init`. Default is 512.
    n_start: int, optional
        Number of multistart initializations for the inner optimizer. Default is 20.
    sp_method: str, optional
        Optimization method passed to SciPy. Default is "L-BFGS-B" without constraints and
        "SLSQP" with constraints.
    sp_tol: float, optional
        Tolerance for the SciPy optimizer. Default is sqrt(machine epsilon).
    relax_constraints: float, optional
        Constraint relaxation, see `SEGO`. Default is 0.0.
    seed: int, optional
        Base random seed. The multistart points and the scenarios of the acquisition
        function use independent streams derived from the seed of each iteration, so runs
        are reproducible while the scenarios change at every iteration. Default is None,
        which gives different draws on each run.
    """

    def __init__(
        self,
        state: State,
        *,
        acq_init: BatchAcqInit | None = None,
        batch_size: int = 3,
        n_samples: int = 512,
        n_start: int = 20,
        sp_method: str | None = None,
        sp_tol: float = np.sqrt(np.finfo(float).eps),
        relax_constraints: float = 0.0,
        seed: int | None = None,
    ):
        self.batch_size = batch_size
        self.n_samples = n_samples

        if acq_init is None:
            acq_init = init_q_log_ei

        if sp_method is None:
            sp_method = "SLSQP" if state.problem.num_cstr > 0 else "L-BFGS-B"

        super().__init__(
            state,
            acq_init=acq_init,
            n_start=n_start,
            select_fidelity=False,
            relax_constraints=relax_constraints,
            sp_method=sp_method,
            sp_tol=sp_tol,
            seed=seed,
        )

    def validate_config(self, state: State) -> None:

        if state.problem.num_obj > 1:
            raise Exception("Multi-objective not implemented.")

        if state.problem.num_fidelity > 1:
            raise Exception("Multi-fidelity not implemented.")

        for dv in state.problem.design_space.design_variables:
            if not isinstance(dv, ds.FloatVariable):
                raise Exception("Mixed variables not implemented.")

        if not callable(self.acq_init):
            raise TypeError("`acq_init` must be a callable initializer.")

        for name in ("batch_size", "n_samples", "n_start"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer, got {value}.")

        if not self.sp_tol > 0:
            raise ValueError(f"sp_tol must be positive, got {self.sp_tol}.")

        if self.relax_constraints < 0:
            raise ValueError(
                f"relax_constraints must be non-negative, got {self.relax_constraints}."
            )

        if state.problem.num_cstr > 0:
            if self.sp_method.lower() not in CONSTRAINED_SP_METHODS:
                raise ValueError(
                    f"sp_method '{self.sp_method}' does not support constraints, "
                    f"use one of {CONSTRAINED_SP_METHODS}."
                )

        obj_required_methods = [
            "predict_values",
            "predict_covariances",
        ]

        for method in obj_required_methods:
            if not callable(getattr(state.obj_models[0], method, None)):
                raise TypeError(f"Objective model requires: '{method}' method.")

        cstr_required_methods = ["predict_values"]
        if self.relax_constraints > 0:
            cstr_required_methods.append("predict_variances")

        for c_id in range(state.problem.num_cstr):
            for method in cstr_required_methods:
                if not callable(getattr(state.cstr_models[c_id], method, None)):
                    raise TypeError(f"Constraint model requires: '{method}' method.")

    def build_scipy_objective(
        self, state: State, rng: np.random.Generator | None = None
    ):
        acq = self.acq_init(state, self.batch_size, n_samples=self.n_samples, rng=rng)
        return lambda x: -float(acq(x.reshape(self.batch_size, -1)))

    def build_scipy_constraints(self, state: State) -> list[dict]:
        # replicates each point constraint on every point of the flattened batch
        batch_cstr = []
        for cstr in super().build_scipy_constraints(state):
            for i in range(self.batch_size):
                batch_cstr.append(
                    {
                        "type": cstr["type"],
                        "fun": lambda x, f=cstr["fun"], i=i: f(
                            x.reshape(self.batch_size, -1)[i]
                        ),
                    }
                )
        return batch_cstr

    def get_location(self, state: State, seed: int | None = None) -> np.ndarray:
        """
        Find the batch of locations to sample by maximizing the batch acquisition function.

        Parameters
        ----------
        state : State
            Optimization state.
        seed : int, optional
            Seed of the iteration, derived by `get_infill`. It sets the multistart points and
            the optimizer. The scenarios of the acquisition function use an independent
            stream derived from it. Default is None (not seeded).

        Returns
        -------
        np.ndarray of shape (batch_size, num_dim)
            Batch in the scaled design space.
        """

        acq_log = state.iter_log.setdefault("acquisition", {})

        num_var = self.batch_size * state.problem.num_dim

        # the scenarios get their own stream, independent of the multistart seed, but
        # still determined by the iteration seed (fresh entropy if the seed is None)
        scenario_rng = np.random.default_rng(
            np.random.SeedSequence(None if seed is None else [seed, 1])
        )

        scipy_obj = self.build_scipy_objective(state, rng=scenario_rng)
        scipy_cstr = self.build_scipy_constraints(state)

        gen_t0 = perf_counter()
        sampler = stats.qmc.LatinHypercube(d=num_var, rng=seed)
        multi_x0 = sampler.random(self.n_start)
        acq_log["generate_init_points_time"] = perf_counter() - gen_t0

        res = multistart_minimize(
            scipy_obj,
            bounds=np.array([[0, 1]] * num_var),
            multi_x0=multi_x0,
            constraints=scipy_cstr,
            seed=seed,
            tol=self.sp_tol,
            method=self.sp_method,
        )

        acq_log["batch_acq"] = -res.fun

        return res.x.reshape(self.batch_size, -1)
