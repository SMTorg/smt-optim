from dataclasses import dataclass

import numpy as np
import scipy.optimize as so
import scipy.stats as stats
import smt.design_space as ds
from smt.sampling_methods import LHS

from smt_optim.utils.constraints import compute_rscv_sp
from smt_optim.utils.design_space import (
    correct_design_points,
    descale_design_points,
    get_design_space_scaling,
    get_order_constraints,
    has_hierarchy,
    sample_hierarchical,
    scale_design_points,
)


@dataclass
class MultistartResult:
    x: np.ndarray
    fun: float
    multi_x0: np.ndarray
    multi_x: np.ndarray
    multi_f: np.ndarray
    multi_rscv: np.ndarray
    multi_sp_res: list  # ScipPy results


def multistart_minimize(func, bounds, **kwargs):

    num_dim = bounds.shape[0]

    # constraints
    constraints = kwargs.pop("constraints", [])
    num_cstr = len(constraints)

    # multistart number
    n_start = kwargs.pop("n_start", 10 * num_dim)

    multi_x0 = kwargs.pop("multi_x0", None)

    # tolerance
    tol = kwargs.pop("tol", np.sqrt(np.finfo(float).eps))

    # max iteration per start
    kwargs.pop("max_iter", 50 * num_dim)

    # SciPy optimization method
    method = kwargs.pop("method", None)

    # seed for reproducibility
    seed = kwargs.pop("seed", None)

    if kwargs:
        raise TypeError(f"Unexpected keyword arguments: {list(kwargs.keys())}")

    if multi_x0 is None:
        sampler = stats.qmc.LatinHypercube(
            d=num_dim, seed=seed
        )  # (tested) with random_state = None -> random
        multi_x0 = sampler.random(n_start)
        multi_x0 = stats.qmc.scale(multi_x0, bounds[:, 0], bounds[:, 1])
    else:
        n_start = multi_x0.shape[0]

    multi_x = np.empty_like(multi_x0)
    multi_f = np.empty(multi_x0.shape[0])
    multi_rscv = np.zeros(multi_x0.shape[0])
    multi_sp_res = []

    if method is None:
        # unconstrained problem --> use L-BFGS-B
        if num_cstr == 0:
            method = "L-BFGS-B"

        # constrained problem --> use SLSQP
        else:
            method = "SLSQP"

    for i in range(multi_x0.shape[0]):
        res = so.minimize(
            func,
            x0=multi_x0[i, :],
            bounds=bounds,
            method=method,
            constraints=constraints,
            tol=tol,
            options={"maxiter": 50 * num_dim},
        )

        # check bounds
        x = np.clip(res.x, bounds[:, 0], bounds[:, 1])
        multi_x[i, :] = x
        multi_f[i] = func(res.x)

        multi_sp_res.append(res)

        if num_cstr > 0:
            multi_rscv[i] = compute_rscv_sp(x, constraints)

    if num_cstr == 0:
        feas_mask = np.full(n_start, True)
    else:
        feas_mask = multi_rscv <= np.sqrt(tol)  # *2
    if len(multi_f[feas_mask]) != 0:
        idx = np.argmin(multi_f[feas_mask])
        fmin = multi_f[feas_mask][idx]
        xmin = multi_x[feas_mask][idx]
    else:
        idx = np.argmin(multi_rscv)
        fmin = multi_f[idx]
        xmin = multi_x[idx]

    # TODO: add final optimization round

    res = MultistartResult(
        x=xmin,
        fun=fmin,
        multi_x0=multi_x0,
        multi_x=multi_x,
        multi_f=multi_f,
        multi_rscv=multi_rscv,
        multi_sp_res=multi_sp_res,
    )

    return res


def _eval_rscv(x: np.ndarray, constraints: list[dict]) -> float:
    rscv_sq = 0.0
    for c_dict in constraints:
        if c_dict["type"] == "ineq":
            rscv_sq += min(0.0, float(c_dict["fun"](x))) ** 2
        else:
            rscv_sq += float(c_dict["fun"](x)) ** 2
    return float(np.sqrt(rscv_sq))


def mixvar_multistart_minimize(
    func, design_space: ds.BaseDesignSpace, constraints: list = [], **kwargs
):

    method = kwargs.get("method", "Cobyla")
    tol = kwargs.get("tol", np.sqrt(np.finfo(float).eps))
    seed = kwargs.get("seed", None)
    x_step = kwargs.pop("x_step", None)
    x_factor = kwargs.pop("x_factor", None)

    n_cont = 0
    cont_mask = np.full(design_space.n_dv, False)
    for idx, dv in enumerate(design_space.design_variables):
        if isinstance(dv, ds.FloatVariable):
            n_cont += 1
            cont_mask[idx] = True

    hierarchical = has_hierarchy(design_space)
    if x_step is None or x_factor is None:
        x_step, x_factor = get_design_space_scaling(design_space)
    if hierarchical:
        constraints = list(constraints) + get_order_constraints(
            design_space, x_step, x_factor
        )

    n_small = kwargs.pop("n_start", 20)
    n_large = kwargs.pop("n_large", n_small * 10)

    if hierarchical:
        x_large_raw = sample_hierarchical(design_space, n_large, seed=seed)
        x_large = scale_design_points(x_large_raw, x_step, x_factor)
    else:
        # generate mixvar LHS
        # issue with seed parameter
        sampler = LHS(
            xlimits=design_space.get_unfolded_num_bounds(), criterion="ese", seed=seed
        )
        x_large = sampler(n_large)
        # quick fix for the seed parameter issue
        x_large, _ = design_space.fold_x(x_large)

    n_candidates = x_large.shape[0]
    func_val = np.empty(n_candidates)
    rscv = np.zeros(n_candidates)

    for idx in range(n_candidates):
        func_val[idx] = func(x_large[idx, :])
        rscv[idx] = _eval_rscv(x_large[idx, :], constraints)

    sorted_idx = np.lexsort((func_val, rscv))
    x_small = x_large[sorted_idx, :][: min(n_small, n_candidates), :].copy()

    multi_x0 = x_small.copy()
    multi_x = x_small.copy()
    multi_f = func_val[sorted_idx][: x_small.shape[0]].copy()
    multi_rscv = rscv[sorted_idx][: x_small.shape[0]].copy()
    multi_sp_res = []

    if n_cont > 0 and method is not None:

        def _make_wrapper(x_ref_fixed: np.ndarray, mask: np.ndarray, fun):
            def _wrapped(x_cont):
                x = x_ref_fixed.copy()
                x[mask] = x_cont
                return fun(x)

            return _wrapped

        for idx in range(x_small.shape[0]):
            x_ref = x_small[idx, :].copy()
            multi_x0[idx, :] = x_ref

            if hierarchical:
                x_raw = descale_design_points(x_ref, x_step, x_factor)
                _, is_acting = correct_design_points(design_space, x_raw)
                opt_mask = cont_mask & is_acting[0]
            else:
                opt_mask = cont_mask

            n_opt = int(np.sum(opt_mask))
            if n_opt == 0:
                multi_x[idx, :] = x_ref
                multi_f[idx] = func(x_ref)
                multi_rscv[idx] = _eval_rscv(x_ref, constraints)
                multi_sp_res.append(None)
                continue

            opt_bounds = np.array([[0.0, 1.0]] * n_opt)
            x0 = x_ref[opt_mask]

            wrapped_func = _make_wrapper(x_ref, opt_mask, func)
            wrapped_cstr = [
                {
                    **c_dict,
                    "fun": _make_wrapper(x_ref, opt_mask, c_dict["fun"]),
                }
                for c_dict in constraints
            ]

            res = so.minimize(
                wrapped_func,
                x0=x0,
                bounds=opt_bounds,
                constraints=wrapped_cstr,
                method=method,
                tol=tol,
            )

            x_cand = x_ref.copy()
            x_cand[opt_mask] = np.clip(res.x, 0.0, 1.0)
            if hierarchical:
                x_raw = descale_design_points(x_cand, x_step, x_factor)
                x_corr, _ = correct_design_points(design_space, x_raw)
                x_cand = scale_design_points(x_corr[0], x_step, x_factor)

            multi_x[idx, :] = x_cand
            multi_f[idx] = func(x_cand)
            multi_rscv[idx] = _eval_rscv(x_cand, constraints)
            multi_sp_res.append(res)

    feas_rscv = np.where(multi_rscv <= np.sqrt(tol), 0.0, multi_rscv)
    best_idx = np.lexsort((multi_f, feas_rscv))[0]

    res = MultistartResult(
        x=multi_x[best_idx, :],
        fun=multi_f[best_idx],
        multi_x0=multi_x0,
        multi_x=multi_x,
        multi_f=multi_f,
        multi_rscv=multi_rscv,
        multi_sp_res=multi_sp_res,
    )

    return res
