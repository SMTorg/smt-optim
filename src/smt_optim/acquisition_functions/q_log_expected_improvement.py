from typing import Callable

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from smt_optim.core import State
from .base import BatchAcqFunc, BatchAcqInit


def mc_batch_acq_init(q_acq_func: Callable) -> BatchAcqInit:
    """
    Build a batch acquisition initializer from a Monte-Carlo batch criterion.

    Parameters
    ----------
    q_acq_func : Callable
        Function `q_acq_func(mu, cov, f_min, z)` returning the value to maximize, with `mu` of
        shape (batch_size, 1), `cov` of shape (batch_size, batch_size) and `z` the standard
        normal scenarios of shape (n_samples, batch_size).

    Returns
    -------
    BatchAcqInit
        Initializer `init(state, batch_size, n_samples=512, rng=None)`. The best feasible value
        and the scenarios are fixed once, so the returned function of a batch of shape
        (batch_size, num_dim) is deterministic.
    """

    def init(
        state: State,
        batch_size: int,
        n_samples: int = 512,
        rng: np.random.Generator | int | None = None,
    ) -> BatchAcqFunc:
        model = state.obj_models[0]
        f_min = state.get_best_sample(ctol=0.0, scaled=True).obj[0]
        z = stats.norm.ppf(
            stats.qmc.LatinHypercube(d=batch_size, rng=rng).random(n_samples)
        )

        def acq(batch: np.ndarray) -> float:
            return q_acq_func(
                model.predict_values(batch), model.predict_covariances(batch), f_min, z
            )

        return acq

    return init


def q_log_ei(
    mu: np.ndarray,
    cov: np.ndarray,
    f_min: float,
    z: np.ndarray,
    tau_relu: float = 1e-6,
    tau_max: float = 1e-2,
    nugget: float = 1e-9,
) -> float:
    """
    q-Log Expected Improvement (qLogEI) acquisition function.

    From: https://arxiv.org/abs/2310.20708.

    Parameters
    ----------
    mu : np.ndarray
        Mean prediction of the batch of shape (batch_size, 1).
    cov : np.ndarray
        Covariance prediction of the batch of shape (batch_size, batch_size).
    f_min : float
        Best minimum objective value in training data.
    z : np.ndarray
        Standard normal samples of shape (n_samples, batch_size). Keep them fixed to obtain a
        deterministic function of the batch.
    tau_relu : float, optional
        Smoothing parameter of the improvement. Default is 1e-6.
    tau_max : float, optional
        Smoothing parameter of the maximum over the batch. Default is 1e-2.
    nugget : float, optional
        Value added to the diagonal of the covariance matrix for numerical stability. Default
        is 1e-9.

    Returns
    -------
    float
        qLogEI value of the batch. Higher is better.
    """

    # scenarios of shape (n_samples, batch_size)
    L = np.linalg.cholesky(cov + nugget * np.eye(cov.shape[0]))
    y = mu.ravel() + z @ L.T

    # log of the smoothed improvement max(f_min - y, 0) of each point
    scaled_improvement = (f_min - y) / tau_relu
    log_improvement = np.log(
        tau_relu
        * (np.logaddexp(0.0, scaled_improvement) + 0.1 / (1.0 + scaled_improvement**2))
    )

    # smoothed maximum over the batch of each scenario
    log_best = np.max(log_improvement, axis=1, keepdims=True)
    gap = (log_best - log_improvement) / tau_max
    weights = 2.0 / (2.0 + 2.0 * gap + gap**2)
    log_best_improvement = log_best.ravel() + tau_max * np.log(np.sum(weights, axis=1))

    # log of the mean over the scenarios
    return float(logsumexp(log_best_improvement) - np.log(z.shape[0]))


def q_expected_improvement(
    mu: np.ndarray,
    cov: np.ndarray,
    f_min: float,
    z: np.ndarray,
    nugget: float = 1e-9,
) -> float:
    """
    q-Expected Improvement (qEI) acquisition function, estimated by Monte Carlo.

    Parameters
    ----------
    mu : np.ndarray
        Mean prediction of the batch of shape (batch_size, 1).
    cov : np.ndarray
        Covariance prediction of the batch of shape (batch_size, batch_size).
    f_min : float
        Best minimum objective value in training data.
    z : np.ndarray
        Standard normal samples of shape (n_samples, batch_size). Keep them fixed to obtain a
        deterministic function of the batch.
    nugget : float, optional
        Value added to the diagonal of the covariance matrix for numerical stability. Default
        is 1e-9.

    Returns
    -------
    float
        qEI value of the batch. Higher is better.
    """

    L = np.linalg.cholesky(cov + nugget * np.eye(cov.shape[0]))
    y = mu.ravel() + z @ L.T

    improvements = np.maximum(0.0, f_min - np.min(y, axis=1))

    return float(np.mean(improvements))


init_q_log_ei = mc_batch_acq_init(q_log_ei)
init_q_ei = mc_batch_acq_init(q_expected_improvement)
