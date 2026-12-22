import copy
import warnings

import numpy as np
from smt.applications import NestedLHS
from smt.sampling_methods import LHS

from smt_optim.core.state import State
from smt_optim.utils.design_space import (
    correct_design_points,
    has_hierarchy,
    is_design_space,
    sample_hierarchical,
)


def generate_initial_design(state: State, evaluator, config) -> None:

    design_space = state.problem.design_space
    hierarchical = has_hierarchy(design_space)

    # if no initial DoE is defined
    if config.xt_init is None:
        if config.nt_init is None:
            nt_init = max(5, state.problem.num_dim + 1)
        else:
            nt_init = config.nt_init

        if hierarchical:
            if state.problem.num_fidelity == 1:
                doe = sample_hierarchical(design_space, nt_init, seed=config.seed)
                infill = [doe]
            else:
                n_lf = nt_init * (2 ** (state.problem.num_fidelity - 1))
                base_doe = sample_hierarchical(design_space, n_lf, seed=config.seed)
                infill = [
                    base_doe[
                        : nt_init * (2 ** (state.problem.num_fidelity - 1 - lvl))
                    ].copy()
                    for lvl in range(state.problem.num_fidelity)
                ]
        else:
            # mono-fidelity problem
            if state.problem.num_fidelity == 1:
                # mixed-variable problem
                if is_design_space(design_space):
                    # TODO: issue with seed parameter
                    # sampler = MixedIntegerSamplingMethod(LHS,
                    #                                      design_space,
                    #                                      criterion="ese",
                    #                                      seed=config.seed)

                    sampler = LHS(
                        xlimits=design_space.get_unfolded_num_bounds(),
                        criterion="ese",
                        seed=config.seed,
                    )

                # continuous problem
                else:
                    sampler = LHS(
                        xlimits=design_space, criterion="ese", seed=config.seed
                    )

            # multi-fidelity problem
            # Note: NestedLHS uses criterion="ese"
            else:
                # mixed-variable problem
                if is_design_space(design_space):
                    sampler = NestedLHS(
                        design_space=design_space,
                        nlevel=state.problem.num_fidelity,
                        seed=config.seed,
                    )
                # continuous problem
                else:
                    sampler = NestedLHS(
                        xlimits=design_space,
                        nlevel=state.problem.num_fidelity,
                        seed=config.seed,
                    )

            doe = sampler(nt_init)

            # quick fix for the seed parameter issue
            if state.problem.num_fidelity == 1 and is_design_space(design_space):
                doe, _ = design_space.fold_x(doe)

            if state.problem.num_fidelity == 1:
                doe = [doe]
                infill = doe * state.problem.num_fidelity
            else:
                infill = doe

    else:
        infill = copy.deepcopy(config.xt_init)
        if hierarchical:
            corrected_infill = []
            warned = False
            for lvl_x in infill:
                if lvl_x is None:
                    corrected_infill.append(None)
                    continue
                lvl_corr, _ = correct_design_points(design_space, lvl_x)
                if not warned and not np.allclose(
                    np.atleast_2d(lvl_x), lvl_corr, atol=1e-10
                ):
                    warnings.warn(
                        "Initial DoE points did not respect the design space and were corrected."
                    )
                    warned = True
                corrected_infill.append(lvl_corr)
            infill = corrected_infill

    evaluator.sample_func(infill, state)
