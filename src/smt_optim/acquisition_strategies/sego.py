from time import perf_counter
from typing import Callable

import numpy as np
from scipy import stats as stats
from scipy.spatial.distance import cdist

from smt_optim.acquisition_functions import (
    AcqInit,
    legacy_acq_init,
    log_ei,
)
from smt_optim.surrogate_models.base import Surrogate
from smt_optim.acquisition_strategies import AcquisitionStrategy

# from smt_optim.surrogate_models.smt import SmtMFK

from smt_optim.core.state import State
from smt_optim.subsolvers.multistart import mixvar_multistart_minimize
from smt_optim.utils.design_space import has_hierarchy, has_mixed_vars


from smt_optim.subsolvers import multistart_minimize

FIDELITY_CRITERIA = ("obj-only", "optimistic", "pessimistic", "average", "cstr-only")
VAR_RED_CORRECTIONS = (None, "max", "closest")
CONSTRAINED_SP_METHODS = ("slsqp", "cobyla", "cobyqa", "trust-constr")
EQUALITY_SP_METHODS = ("slsqp", "cobyla", "cobyqa", "trust-constr")


class SEGO(AcquisitionStrategy):
    """
    Multi-Fidelity Super Efficient Global Optimization (MF-SEGO) strategy.

    This acquisition strategy can perform Efficient Global Optimization (EGO) (unconstrained optimization),
    SEGO (constrained optimization), and MF-SEGO (multi-fidelity unconstrained or constrained optimization).

    It is compatible with various acquisition functions, including:
    - expected improvement,
    - log expected improvement,
    - probability of improvement, and
    - log probability of improvement.

    The constraints are handled by maximizing the acquisition function with respect to predictions from
    constraint surrogate models, instead of using the Probability-of-Improvement approach.

    In the multi-fidelity setting, the acquisition function is first maximized, followed by fidelity level selection.
    This strategy maintains a nested Design of Experiments (DoE), meaning that for each new fidelity level sampled,
    all lower-fidelity levels are also requested to be sampled.

    MF-SEGO offers different fidelity selection criteria:
    - obj-only,
    - optimistic,
    - pessimistic,
    - average, and
    - cstr-only (single constraint only).

    Parameters
    ----------
    state : State
        Optimization state containing surrogate models, data, and problem definition.

    Other Parameters
    ----------------
    All of the following are keyword-only arguments of ``__init__``.

    acq_func: callable, optional
        Scalar acquisition function ``(mu, s2, f_min) -> float`` used to rank candidate points. It is wrapped
        with `legacy_acq_init` and ignored if `acq_init` is given. Default = `log_ei`.
    acq_init: callable, optional
        Acquisition initializer ``(state) -> acq`` where ``acq(x)`` maps an array of shape (n, num_dim) to an
        array of shape (n, 1) (higher is better). It is called once per iteration. Default = None
        (use `acq_func`).
    n_start: int, optional
        Number of multistart initializations for the inner optimizer. Default = None
        (``clip(10 * num_dim, 20, 50)``).
    fidelity_crit: {"obj-only", "optimistic", "pessimistic", "average", "cstr-only"}, optional
        Criterion used to select the fidelity level. Default = "obj-only".
    select_fidelity: bool, optional
        If False, always evaluate the highest fidelity level (and thus all levels, given the nested DoE).
        Default = True.
    relax_constraints: float, optional
        Margin multiplier to relax the constraints using the variance predicted by the surrogate models (relax * sigma).
        Must be non-negative. A value above 0 requires the constraint models to implement `predict_variances`.
        Default is 0.0 (no relaxation).
    cr_override: list of float or np.ndarray, optional
        Evaluation cost of each fidelity level used for fidelity selection instead of the problem costs. It must
        contain one item per fidelity level, ordered from lowest to highest fidelity. Default = None
        (use the problem costs).
    sp_method: str, optional
        Optimization method passed to SciPy. When the problem has constraints, it must be one of "SLSQP", "COBYLA",
        "COBYQA" or "trust-constr". Default = "SLSQP".
    sp_tol: float, optional
        Tolerance for the SciPy optimizer. Must be positive. Default = sqrt(machine epsilon).
    var_red_corr: {None, "max", "closest"}, optional
        Correction applied to the predicted variance of each fidelity level before computing the variance reduction
        used for fidelity selection. The variance of the highest-fidelity training points, which is not zero for
        ill-conditioned or noisy models, is used as a baseline and subtracted (negative values are clipped to 0), so
        that this residual variance is not attributed to a reducible uncertainty. Only used in the multi-fidelity
        setting.

        - None: no correction.
        - "max": subtracts, for each level, the maximum variance over the highest-fidelity training points.
        - "closest": subtracts, for each prediction point and level, the variance of the closest
          highest-fidelity training point.

        Default = None.
    seed: int, optional
        Base random seed of the multistart sampling and optimization. The seed used at each iteration is derived
        from `seed` and the iteration number, so runs are reproducible while the points change at every iteration.
        Default = None (not seeded).

    Notes
    -----
    The default `n_start` already scales with the problem dimension (up to 50). For problems with many
    constraints or a highly multimodal acquisition function, a larger `n_start` may still be needed.

    The location of the infill point(s) is found by `get_location` and the fidelity level by `get_fidelity`.
    Both can be overridden in a subclass; `get_location` may return several points.

    This acquisition strategy is designed to work with SMT's surrogate models. In the multi-fidelity setting,
    SMT's MFK model must be used.
    """

    def __init__(
        self,
        state: State,
        *,
        acq_func: Callable = log_ei,
        acq_init: AcqInit | None = None,
        n_start: int | None = None,
        fidelity_crit: str = "obj-only",
        select_fidelity: bool = True,
        relax_constraints: float = 0.0,
        cr_override: list[float] | np.ndarray | None = None,
        sp_method: str = "SLSQP",
        sp_tol: float = float(np.sqrt(np.finfo(float).eps)),
        var_red_corr: str | None = None,
        seed: int | None = None,
    ):
        """
        Initialize the SEGO acquisition strategy.

        Parameters
        ----------
        state : State
            Optimization state.

        See the class docstring for the description of the keyword-only arguments.
        """
        super().__init__()

        self.state = state
        self.acq_init = acq_init if acq_init is not None else legacy_acq_init(acq_func)
        self.n_start = n_start
        self.fidelity_crit = fidelity_crit
        self.select_fidelity = select_fidelity
        self.relax_constraints = relax_constraints
        self.cr_override = cr_override
        self.sp_method = sp_method
        self.sp_tol = sp_tol
        self.var_red_corr = var_red_corr
        self.seed = seed

        if state and self.n_start is None:
            self.n_start = int(np.clip(10 * state.problem.num_dim, 20, 50))

        self.fmin: float | None = None  # current best feasible objective value

        self.validate_config(self.state)

    def validate_config(self, state: State) -> None:
        """
        Validate the strategy configuration against the optimization state.

        Parameters
        ----------
        state : State
            Optimization state containing the problem definition and surrogate models.

        Raises
        ------
        ValueError
            If the problem or an option value is not supported.
        TypeError
            If an option has the wrong type or a surrogate model lacks a required method.
        """

        if state.problem.num_obj > 1:
            raise ValueError(
                "SEGO only supports mono-objective problems. Use MOSEGO instead."
            )

        if not callable(self.acq_init):
            raise TypeError("`acq_init` must be a callable initializer.")

        if not isinstance(self.n_start, (int, np.integer)) or self.n_start < 1:
            raise ValueError(f"n_start must be a positive integer, got {self.n_start}.")

        if self.fidelity_crit not in FIDELITY_CRITERIA:
            raise ValueError(
                f"fidelity_crit must be one of {FIDELITY_CRITERIA}, got '{self.fidelity_crit}'."
            )

        if (
            self.fidelity_crit == "cstr-only"
            and self.select_fidelity
            and state.problem.num_fidelity > 1
            and state.problem.num_cstr != 1
        ):
            raise ValueError(
                "fidelity_crit 'cstr-only' requires exactly one constraint."
            )

        if self.var_red_corr not in VAR_RED_CORRECTIONS:
            raise ValueError(
                f"var_red_corr must be one of {VAR_RED_CORRECTIONS}, got '{self.var_red_corr}'."
            )

        if self.relax_constraints < 0:
            raise ValueError(
                f"relax_constraints must be non-negative, got {self.relax_constraints}."
            )

        if self.sp_tol <= 0:
            raise ValueError(f"sp_tol must be positive, got {self.sp_tol}.")

        if self.cr_override is not None:
            if not isinstance(self.cr_override, (list, tuple, np.ndarray)):
                raise TypeError(
                    "cr_override must be a list or np.ndarray with one cost per fidelity level, "
                    f"got {type(self.cr_override).__name__}."
                )

            if (
                np.ndim(self.cr_override) != 1
                or len(self.cr_override) != state.problem.num_fidelity
            ):
                raise ValueError(
                    f"cr_override must contain {state.problem.num_fidelity} items (one per fidelity level), "
                    f"got shape {np.shape(self.cr_override)}."
                )

        if state.problem.num_cstr > 0:
            if self.sp_method.lower() not in CONSTRAINED_SP_METHODS:
                raise ValueError(
                    f"sp_method '{self.sp_method}' does not support constraints, "
                    f"use one of {CONSTRAINED_SP_METHODS}."
                )

            has_equal = any(c.equal is not None for c in state.problem.cstr_configs)
            if (
                has_equal
                and self.relax_constraints == 0
                and self.sp_method.lower() not in EQUALITY_SP_METHODS
            ):
                raise ValueError(
                    f"sp_method '{self.sp_method}' does not support equality constraints, "
                    f"use one of {EQUALITY_SP_METHODS}."
                )

        obj_required_methods = [
            "predict_values",
            "predict_variances",
        ]

        for method in obj_required_methods:
            if not callable(getattr(state.obj_models[0], method, None)):
                raise TypeError(f"Objective model requires: '{method}' method.")

        cstr_required_methods = [
            "predict_values",
        ]
        if self.relax_constraints > 0:
            cstr_required_methods.append("predict_variances")

        for c_id in range(state.problem.num_cstr):
            for method in cstr_required_methods:
                if not callable(getattr(state.cstr_models[c_id], method, None)):
                    raise TypeError(f"Constraint model requires: '{method}' method.")

    def get_infill(self, state: State) -> list[np.ndarray | None]:
        """
        Compute the next infill point(s) using the acquisition strategy.

        Parameters
        ----------
        state : State
            Current optimization state, including surrogate models and data.

        Returns
        -------
        list of ndarray or None
            One entry per fidelity level. Entry `l` is an array of shape (num_points_l, num_dim)
            with the points to sample at level `l`, or None if no point is sampled at that level.
            A point whose selected level is `L` is requested at all levels `0, ..., L` (nested DoE).

        Notes
        -----
        This method:
        - Gets the infill location(s) from `get_location`
        - Selects the fidelity level of each point with `get_fidelity`
        - Logs `fmin` and `fid_crit_time` in `state.iter_log["acquisition"]`
        - Derives the iteration seed from `seed` and `state.iter`
        """

        iter_seed = (
            None
            if self.seed is None
            else int(
                np.random.SeedSequence([self.seed, state.iter]).generate_state(1)[0]
            )
        )

        # fresh log for this iteration, shared with `get_location` (which writes into the same dict)
        acq_data = state.iter_log["acquisition"] = dict()

        # gets the current best feasible objective value from the scaled dataset
        best_sample = state.get_best_sample(ctol=0.0, scaled=True)
        self.fmin = best_sample.obj[0]  # mono-objective only
        acq_data["fmin"] = self.fmin

        next_x = np.asarray(self.get_location(state, seed=iter_seed))
        if next_x.ndim != 2 or next_x.shape[1] != state.problem.num_dim:
            raise ValueError(
                f"`get_location` must return an array of shape (num_points, {state.problem.num_dim}), "
                f"got {next_x.shape}."
            )

        # selects highest fidelity level to sample
        fid_crit_t0 = perf_counter()
        levels = np.asarray(self.get_fidelity(next_x, state))

        # keeps the DoE nested -> requests sampling all lower fidelity levels
        infills = []
        for lvl in range(state.problem.num_fidelity):
            mask = levels >= lvl
            if np.any(mask):
                infills.append(next_x[mask].copy())
            else:
                infills.append(None)

        fid_crit_t1 = perf_counter()
        acq_data["fid_crit_time"] = fid_crit_t1 - fid_crit_t0

        return infills

    def build_scipy_objective(self, state: State) -> Callable:
        """
        Build the SciPy objective (to minimize) from the acquisition function.

        The acquisition function is initialized once with `acq_init(state)`, so quantities that do
        not depend on the candidate point are computed once per iteration. Its sign is flipped
        since SciPy minimizes.

        Parameters
        ----------
        state : State
            Current optimization state.

        Returns
        -------
        Callable
            Function of a 1D array `x` of shape (num_dim,) returning a float.
        """

        acq = self.acq_init(state)
        return lambda x: -float(acq(x.reshape(1, -1)).item())

    def build_scipy_constraints(self, state: State) -> list[dict]:
        return build_scipy_constraints(state, self.relax_constraints)

    def get_location(self, state: State, seed: int | None = None) -> np.ndarray:
        """
        Find the location(s) to sample by maximizing the acquisition function.

        This is the hook to override to change how the infill location is found. It builds the
        acquisition function with `acq_init`, then runs a constrained multistart optimization
        (SciPy, controlled by `sp_method`, `sp_tol`, `n_start` and `seed`). Subclasses overriding
        this method must accept the `seed` argument. Mixed-variable
        problems use the dedicated mixed-variable multistart.

        Parameters
        ----------
        state : State
            Current optimization state, including surrogate models and data.
        seed : int, optional
            Seed of this iteration, derived by `get_infill`. Default = None (not seeded).

        Returns
        -------
        np.ndarray of shape (num_points, num_dim)
            Location(s) in the scaled design space. `get_infill` requires this 2D shape, so
            subclasses only need to override this method to reuse the fidelity selection.
            This implementation returns a single point, i.e. `num_points = 1`.

        Notes
        -----
        The time spent generating the multistart points is stored in
        `state.iter_log["acquisition"]["generate_init_points_time"]` (continuous problems only).
        """

        acq_log = state.iter_log.setdefault("acquisition", {})

        # scipy objective wrapper
        scipy_obj = self.build_scipy_objective(state)

        # scipy constraint wrapper (for scipy, the feasible domain is g >= 0)
        scipy_cstr = self.build_scipy_constraints(state)

        mix_var = has_mixed_vars(state.problem.design_space) or has_hierarchy(
            state.problem.design_space
        )

        # TODO: merge continuous and mixvar multistart optimization
        if not mix_var:
            # generate starting points for the multistart optimization
            gen_t0 = perf_counter()
            # multi_x0 = self.generate_multistart_points(optimizer)
            sampler = stats.qmc.LatinHypercube(d=state.problem.num_dim, rng=seed)
            multi_x0 = sampler.random(self.n_start)
            gen_t1 = perf_counter()
            acq_log["generate_init_points_time"] = gen_t1 - gen_t0

            res = multistart_minimize(
                scipy_obj,
                bounds=np.array([[0, 1]] * state.problem.num_dim),
                multi_x0=multi_x0,
                constraints=scipy_cstr,
                seed=seed,
                tol=self.sp_tol,
                method=self.sp_method,
            )
        else:
            res = mixvar_multistart_minimize(
                scipy_obj,
                design_space=state.problem.design_space,
                constraints=scipy_cstr,
                n_start=self.n_start,
                method=self.sp_method,
                tol=self.sp_tol,
                seed=seed,
                x_step=state.x_step,
                x_factor=state.x_factor,
            )

        # next infill location, shape (1, num_dim)
        return res.x.reshape(1, -1)

    def get_fidelity(self, next_x: np.ndarray, state: State) -> list[int] | np.ndarray:
        """
        Select the highest fidelity level to sample at the given point(s).

        Parameters
        ----------
        next_x : np.ndarray of shape (num_points, num_dim)
            The point(s) to sample at.
        state : State
            The current optimization state.

        Returns
        -------
        levels : list of int or np.ndarray of int
            Selected fidelity level of each point in `next_x`, with `num_points` entries (0 is the lowest level).
            The highest level is selected if the problem is mono-fidelity or `select_fidelity` is False.

        Notes
        -----
        This method takes into account the problem's cost model and the available surrogate models.
        """

        num_points = next_x.shape[0]

        if state.problem.num_fidelity > 1 and self.select_fidelity:
            all_surrogates = []
            for o_surrogate in state.obj_models:
                all_surrogates.append(o_surrogate)
            for c_surrogate in state.cstr_models:
                all_surrogates.append(c_surrogate)

            if self.cr_override is not None:
                costs = self.cr_override
            else:
                costs = state.problem.costs

            levels, s2_red_norm = select_fidelity_level(
                next_x,
                costs,
                all_surrogates,
                self.fidelity_crit,
                self.var_red_corr,
            )

        else:
            levels = [(state.problem.num_fidelity - 1) for _ in range(num_points)]

        return levels


def corrected_predict_variances_all_levels(
    x_pred: np.ndarray, model, method: str = "max"
) -> tuple[np.ndarray, list]:
    """
    Predict the variance at all fidelity levels for given prediction points `x_pred`.

    Parameters
    ----------
    x_pred: np.ndarray of shape (num_points, num_dim)
        Prediction points.
    model: MFK
        SMT's MFK model.
    method: str, optional
        Correction method for ill-conditioned models.

    Returns
    -------
    np.ndarray
        Variances for all points at all fidelity levels.
    list[float]
        The squared correlation coefficient for each level.

    Notes
    -----
    If `method` is set to `None`, no correction is performed. If set to `max`, the maximum variance for each level is
    subtracted  to the variance of `x_pred`. If set to `closest`, for each prediction point and each fidelity level
    the variance of the closest training point is subtracted  to the predicted variance.
    """

    noise2, rho2 = model.predict_variances_all_levels(model.X[-1])

    if method is None:
        noise2_corr = np.zeros((x_pred.shape[0], noise2.shape[1]))
    elif method == "max":
        noise2_corr = (
            np.max(noise2, axis=0).reshape(1, -1).repeat(x_pred.shape[0], axis=0)
        )
    elif method == "closest":
        min_dist_idx = np.argmin(cdist(x_pred, model.X[-1]), axis=1)
        noise2_corr = noise2[min_dist_idx, :]
    else:
        raise Exception(f"`{method}` is not a valid method.")

    s2, rho2 = model.predict_variances_all_levels(x_pred)
    s2_corr = np.clip(s2 - noise2_corr, 0, np.inf)

    return s2_corr, rho2


def compute_sigma2_red(x_pred: np.ndarray, surrogate, method=None) -> np.ndarray:
    r"""
    Compute the variance contribution of each fidelity level viewed from the highest fidelity level.

    For a given surrogate model, the output corresponds to

    .. math::
        \sigma_{\text{red}}^2(\ell, \boldsymbol{x}_{i}) = \sum_{\ell'=1}^{\ell}\sigma^2_{(\delta, \ell')}(\boldsymbol{x}_{i}) \prod_{j=\ell'}^{L-1}{\rho^2_j}.

    where :math:`\ell` corresponds to the fidelity level evaluated and :math:`L` to the total number of fidelity level.

    Parameters
    ----------
    x_pred : np.ndarray of shape (num_points, num_dim)
        Prediction points.
    surrogate : Surrogate
        SMT-Optim surrogate model with a model attribute corresponding to a SMT MFK model.
    method : str, optional
        `corrected_predict_variances_all_levels` correction method.

    Returns
    -------
    np.ndarray of shape (num_points, num_level)
        Variance contribution of each level viewed from the highest fidelity level.

    """

    # np.ndarray(num_points, num_levels), list[np.ndarray(num_points)]
    # s2, rho2 = surrogate.model.predict_variances_all_levels(x_pred)
    if getattr(surrogate, "_is_hierarchical", False):
        x_pred, _ = surrogate._prepare_inputs(x_pred)

    s2, rho2 = corrected_predict_variances_all_levels(
        x_pred, surrogate.model, method=method
    )
    num_levels = s2.shape[1]

    tot_rho2 = np.ones((x_pred.shape[0], num_levels))
    s2_red = np.empty((x_pred.shape[0], num_levels))

    for k in range(num_levels):
        for lvl in range(k, num_levels - 1):
            tot_rho2[:, k] *= rho2[lvl][:]

        s2_red[:, k] = s2[:, k] * tot_rho2[:, k]

    # np.array(num_points, num_levels)
    return s2_red


def compute_norm_squared_cost(costs: list[float]) -> np.ndarray:
    r"""
    Compute the normalized total squared cost of each fidelity level.

    The output corresponds to:

    .. math::
        \text{cost}_{\ell} = \left(\sum_{\ell'=1}^{\ell}{c_{\ell'}} \; \bigg/ \; \sum_{\ell'=1}^{L}{c_{\ell'}}\right)^{2}.

    where :math:`\ell` corresponds to the fidelity level evaluated and :math:`L` to the total number of fidelity levels.

    Parameters
    ----------
    costs : list of float
        Evaluation cost of each fidelity level.

    Returns
    -------
    np.ndarray
        Normalized total squared cost of each fidelity level.

    """

    num_levels = len(costs)
    tot_costs2 = np.empty(num_levels)

    for k in range(num_levels):
        tot_costs2[k] = np.sum(costs[0 : k + 1]) ** 2

    # normalize the aggregate costs squared by its maximum
    tot_costs2 /= np.max(tot_costs2)

    return tot_costs2


def compute_norm_sigma2_red(
    x_pred: np.ndarray, norm_costs2: list[float], surrogate, corr_method=None
) -> np.ndarray:
    """
    Normalize the variance reduction of each level by their corresponding normalized total squared costs.

    Parameters
    ----------
    x_pred : np.ndarray of shape (num_points, num_dim)
        Prediction points.
    norm_costs2: list of float
        normalized total squared costs.
    surrogate : Surrogate
        SMT-Optim surrogate model with a model attribute corresponding to a SMT MFK model.
    corr_method : str, optional
        `corrected_predict_variances_all_levels` correction method.

    Returns
    -------
    np.ndarray of shape (num_points, num_level)

    """

    num_levels = len(norm_costs2)

    s2_red = compute_sigma2_red(x_pred, surrogate, corr_method)
    s2_norm = np.empty_like(s2_red)

    for k in range(num_levels):
        s2_norm[:, k] = s2_red[:, k] / norm_costs2[k]

    # if equal 0 somewhere override...
    # has_zero = np.any(s2_norm == 0, axis=1)
    # indices = s2_norm.shape[1] - 1 - np.argmax((s2_norm == 0)[:, ::-1], axis=1)
    # s2_norm[has_zero, indices[has_zero]] = np.inf

    all_zero = np.all(s2_norm == 0, axis=1)
    s2_norm[all_zero, -1] = np.inf

    return s2_norm


def compute_all_s2_red_norm(
    x_pred: np.ndarray, costs: list[float], surrogates: list, corr_method=None
) -> list[np.ndarray]:
    """
    Compute the normalized the variance reduction of all models in the `surrogates` list.

    Parameters
    ----------
    x_pred : np.ndarray of shape (num_points, num_dim)
        Prediction points.
    costs: list of float
        Evaluation cost of each fidelity level.
    surrogates : list of Surrogate
        List of SMT-Optim surrogate models.
    corr_method : str, optional
        `corrected_predict_variances_all_levels` correction method.

    Returns
    -------
    List of np.ndarray of shape (num_points, num_level).

    """

    num_pts = x_pred.shape[0]
    num_levels = len(costs)

    norm_costs2 = compute_norm_squared_cost(costs)

    s2_red_norm = [np.empty((num_pts, num_levels)) for _ in range(len(surrogates))]

    for i, surrogate in enumerate(surrogates):
        s2_red_norm[i] = compute_norm_sigma2_red(
            x_pred, norm_costs2, surrogate, corr_method
        )

    return s2_red_norm


def build_scipy_constraints(state: State, relax: float = 0.0) -> list[dict]:

    scipy_cstr = []

    def append_sp_cstr(func: Callable, type: str) -> None:
        scipy_cstr.append(
            {
                "fun": func,
                "type": type,
            }
        )

    for c_id, c_config in enumerate(state.problem.cstr_configs):
        if c_config.equal is not None:

            def func(
                x,
                value=state.cstr_equal[c_id],
                m=state.cstr_models[c_id],
                r=relax,
            ):
                x = x.reshape(1, -1)
                mu = m.predict_values(x).item()
                if r > 0:
                    s = np.sqrt(max(0.0, m.predict_variances(x).item()))
                    return -np.abs(mu - value) + r * s
                return mu - value

            append_sp_cstr(func, "ineq" if relax > 0 else "eq")

        else:
            if c_config.lower is not None:

                def func(
                    x,
                    value=state.cstr_lower[c_id],
                    m=state.cstr_models[c_id],
                    r=relax,
                ):
                    x = x.reshape(1, -1)
                    mu = m.predict_values(x).item()
                    if r > 0:
                        s = np.sqrt(max(0.0, m.predict_variances(x).item()))
                        return (mu + r * s) - value
                    return mu - value

                append_sp_cstr(func, "ineq")

            if c_config.upper is not None:

                def func(
                    x,
                    value=state.cstr_upper[c_id],
                    m=state.cstr_models[c_id],
                    r=relax,
                ):
                    x = x.reshape(1, -1)
                    mu = m.predict_values(x).item()
                    if r > 0:
                        s = np.sqrt(max(0.0, m.predict_variances(x).item()))
                        return value - (mu - r * s)
                    return value - mu

                append_sp_cstr(func, "ineq")

    return scipy_cstr


def select_fidelity_level(
    x_pred: np.ndarray,
    costs: list[float],
    all_surrogates: list[Surrogate],
    criterion: str = "pessimistic",
    corr_method=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Select the highest fidelity level to sample based on the `criterion`.

    Parameters
    ----------
    x_pred : np.ndarray of shape(num_points, num_dim)
        Prediction points.
    costs : list of float
        Evaluation cost of each fidelity level.
    all_surrogates : list of Surrogate
        List of surrogate models.
    criterion : str, optional
        Fidelity criterion. The possible values are : "obj-only", "optimistic", "pessimistic", "average", and "cstr-only".
    corr_method : str, optional
        `corrected_predict_variances_all_levels` correction method.

    Returns
    -------
    np.ndarray of shape (num_points,)
        Highest fidelity level to sample based on the `criterion`.
    np.ndarray
        The criterion value for each fidelity level. The index corresponds to the corresponding fidelity level.

    Notes
    -----
    The `obj-only` criterion only evaluates the variance reduction of the first objective model. The `optimistic`
    criterion selects the overall lowest fidelity level from all the models. The `pessimistic` criterion selects
    the overall highest fidelity level from all the models. The `average` criterion averages the variance reduction
    of all the models on a fidelity level basis, and selects the level with the highest averaged variance reduction.
    The `cstr-only` criterion only works for a single constraint.

    """

    num_pts: int = x_pred.shape[0]
    # level: np.ndarray = np.zeros(num_pts)

    if criterion == "obj-only":
        surrogates = [all_surrogates[0]]
        s2_red_norm = compute_all_s2_red_norm(x_pred, costs, surrogates, corr_method)
        level = s2_red_norm[0].argmax(axis=1)

    elif criterion == "optimistic":
        s2_red_norm = compute_all_s2_red_norm(
            x_pred, costs, all_surrogates, corr_method
        )

        level = s2_red_norm[0].argmax(axis=1)

        for i in range(1, len(all_surrogates)):
            level = np.vstack((level, s2_red_norm[i].argmax(axis=1))).min(axis=0)

    elif criterion == "pessimistic":
        s2_red_norm = compute_all_s2_red_norm(
            x_pred, costs, all_surrogates, corr_method
        )

        level = s2_red_norm[0].argmax(axis=1)

        for i in range(1, len(all_surrogates)):
            level = np.vstack((level, s2_red_norm[i].argmax(axis=1))).max(axis=0)

    elif criterion == "average":
        # s2_red of each surrogate is normalized by the cost. Should it be normalized after the sum?
        # -> should be the same
        s2_red_norm = compute_all_s2_red_norm(
            x_pred, costs, all_surrogates, corr_method
        )
        s2_red_avg = np.zeros((num_pts, s2_red_norm[0].shape[1]))

        # sum the s2_red from all surrogates
        for i in range(len(all_surrogates)):
            s2_red_avg[:, :] += s2_red_norm[i][:, :]

        level = s2_red_avg.argmax(axis=1)

    elif criterion == "cstr-only":
        if len(all_surrogates) == 1:
            raise Exception("cstr-only criterion requires one constraint surrogate.")

        surrogates = all_surrogates[1:]

        if len(surrogates) > 1:
            raise Exception("cstr-only is not implemented for more than 1 constraints.")

        s2_red_norm = compute_all_s2_red_norm(x_pred, costs, surrogates)

        level = s2_red_norm[0].argmax(axis=1)

    # np.ndarray(num_pts) -> fidelity level for each infill points
    return level, s2_red_norm
