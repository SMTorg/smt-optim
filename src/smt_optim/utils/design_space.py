import numpy as np
import smt.design_space as ds
import smt_design_space_ext as ds_ext


def is_design_space(design_space) -> bool:
    """Return True if ``design_space`` is an SMT ``BaseDesignSpace`` instance."""
    return isinstance(design_space, ds.BaseDesignSpace)


def has_mixed_vars(design_space) -> bool:
    """Return True if ``design_space`` contains non-continuous variables."""
    return any(
        not isinstance(dv, ds.FloatVariable) for dv in design_space.design_variables
    )


def has_hierarchy(design_space) -> bool:
    """
    Return True if ``design_space`` defines hierarchical dependencies or value constraints.

    Supports core ``smt.design_space.DesignSpace`` as well as
    ``smt_design_space_ext`` implementations (``ConfigSpaceDesignSpaceImpl``
    and ``AdsgDesignSpaceImpl``).
    """
    if not is_design_space(design_space):
        return False

    if np.any(design_space.is_conditionally_acting):
        return True

    ext_types = []
    if ds_ext.HAS_CONFIG_SPACE:
        ext_types.append(ds_ext.ConfigSpaceDesignSpaceImpl)
    if ds_ext.HAS_ADSG:
        ext_types.append(ds_ext.AdsgDesignSpaceImpl)

    if ext_types and isinstance(design_space, tuple(ext_types)):
        if design_space._cs is not None and len(design_space._cs.forbidden_clauses) > 0:
            return True

    if getattr(design_space, "_meta_vars", None):
        return True

    return False


def get_design_space_scaling(design_space) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute ``(x_step, x_factor)`` scaling arrays for ``design_space``.

    Only ``FloatVariable`` dimensions are normalized to ``[0, 1]``; integer,
    ordinal, and categorical dimensions keep ``step = 0`` and ``factor = 1``.
    """
    if is_design_space(design_space):
        x_step = np.zeros(design_space.n_dv, dtype=float)
        x_factor = np.ones(design_space.n_dv, dtype=float)
        for idx, dvar in enumerate(design_space.design_variables):
            if isinstance(dvar, ds.FloatVariable):
                x_step[idx] = dvar.lower
                x_factor[idx] = dvar.upper - dvar.lower
        return x_step, x_factor

    bounds = np.asarray(design_space, dtype=float)
    return bounds[:, 0].copy(), (bounds[:, 1] - bounds[:, 0]).copy()


def scale_design_points(
    x: np.ndarray, x_step: np.ndarray, x_factor: np.ndarray
) -> np.ndarray:
    """Return a scaled copy of ``x``."""
    return (np.asarray(x, dtype=float) - x_step) / x_factor


def descale_design_points(
    x_scaled: np.ndarray, x_step: np.ndarray, x_factor: np.ndarray
) -> np.ndarray:
    """Return a descaled copy of ``x_scaled``."""
    return np.asarray(x_scaled, dtype=float) * x_factor + x_step


def get_order_constraints(
    design_space: ds.BaseDesignSpace,
    x_step: np.ndarray,
    x_factor: np.ndarray,
) -> list[dict]:
    """
    Build SciPy inequality constraints for ``ForbiddenLessThanRelation`` clauses.

    ``ForbiddenLessThanRelation(left, right)`` forbids ``left < right``, which
    translates to ``left - right >= 0`` in unscaled coordinates.
    """
    if not (
        ds_ext.HAS_CONFIG_SPACE
        and isinstance(design_space, ds_ext.ConfigSpaceDesignSpaceImpl)
        and design_space._cs is not None
    ):
        return []

    from ConfigSpace import ForbiddenLessThanRelation

    hp_to_idx = {name: idx for idx, name in enumerate(design_space._cs.keys())}
    constraints: list[dict] = []
    for clause in design_space._cs.forbidden_clauses:
        if isinstance(clause, ForbiddenLessThanRelation):
            i_left = hp_to_idx.get(clause.left.name)
            i_right = hp_to_idx.get(clause.right.name)
            if i_left is None or i_right is None:
                continue

            def _ineq(x, il=i_left, ir=i_right, s=x_step, f=x_factor):
                return float((x[il] * f[il] + s[il]) - (x[ir] * f[ir] + s[ir]))

            constraints.append({"type": "ineq", "fun": _ineq})

    return constraints


def correct_design_points(
    design_space: ds.BaseDesignSpace, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Correct design vectors and return ``(x_corr, is_acting)`` without mutating inputs."""
    x_in = np.atleast_2d(np.asarray(x, dtype=float)).copy()
    x_corr, is_acting = design_space.correct_get_acting(x_in)
    return (
        np.atleast_2d(np.asarray(x_corr, dtype=float)),
        np.atleast_2d(np.asarray(is_acting, dtype=bool)),
    )


def sample_hierarchical(
    design_space: ds.BaseDesignSpace, n: int, seed=None
) -> np.ndarray:
    """
    Sample ``n`` valid points from a mixed or hierarchical SMT design space.

    Respects ``seed`` deterministically for core ``smt.design_space.DesignSpace``
    (whose cached ``sampler`` otherwise ignores new seeds) and delegates
    directly to ``sample_valid_x`` for ``smt-design-space-ext`` spaces.
    """
    if n <= 0:
        return np.empty((0, design_space.n_dv), dtype=float)

    is_ext_cs = ds_ext.HAS_CONFIG_SPACE and isinstance(
        design_space, ds_ext.ConfigSpaceDesignSpaceImpl
    )
    saved_sampler = getattr(design_space, "sampler", None)
    restore_sampler = False

    try:
        if not is_ext_cs and seed is not None and hasattr(design_space, "sampler"):
            design_space.sampler = None
            restore_sampler = True

        x_sampled, _ = design_space.sample_valid_x(n, seed=seed)
    finally:
        if restore_sampler:
            design_space.sampler = saved_sampler

    return np.atleast_2d(np.asarray(x_sampled, dtype=float))
