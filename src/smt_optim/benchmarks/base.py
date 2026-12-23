import functools
from abc import ABC
from typing import Callable

import numpy as np

from pymoo.core.problem import Problem as PymooProblem


class _DimChecked:
    """Callable validating the input shape against ``problem.num_dim``.

    A 1-D input of shape ``(num_dim,)`` is always accepted. A 2-D input of shape
    ``(n, num_dim)`` is accepted only if the problem has the ``batch`` tag.
    For backward compatibility, one-dimensional ``batch`` problems also accept a
    scalar or a 1-D array of any length, interpreted as points.
    """

    def __init__(self, problem, func):
        self.problem = problem
        self.func = func

    def __call__(self, x, *args, **kwargs):
        prob = self.problem
        x_arr = np.asarray(x)
        is_batch = "batch" in prob.tags

        if is_batch and prob.num_dim == 1 and x_arr.ndim <= 1:
            return self.func(x, *args, **kwargs)

        max_ndim = 2 if is_batch else 1
        if x_arr.ndim not in range(1, max_ndim + 1) or x_arr.shape[-1] != prob.num_dim:
            expected = f"({prob.num_dim},)"
            if max_ndim == 2:
                expected += f" or (n, {prob.num_dim})"
            raise ValueError(
                f"{prob.name}: expected input of shape {expected}, got {x_arr.shape}."
            )

        return self.func(x, *args, **kwargs)


def _wrap_callables(problem, obj):
    if obj is None:
        return None
    if isinstance(obj, (list, tuple)):
        return [_wrap_callables(problem, o) for o in obj]
    return _DimChecked(problem, obj)


class BenchmarkProblem(ABC):
    name: str = None
    num_dim: int = None
    num_obj: int = None
    num_cstr: int = None
    num_fidelity: int = None

    bounds: np.ndarray = None
    objective: Callable | list[Callable] = None
    constraints: list = None

    tags: list = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        if "__init__" not in cls.__dict__:
            return

        init = cls.__init__

        @functools.wraps(init)
        def init_and_wrap(self, *args, **kw):
            self._init_depth = getattr(self, "_init_depth", 0) + 1
            try:
                init(self, *args, **kw)
            finally:
                self._init_depth -= 1

            # only the outermost __init__ wraps (subclasses call their parent's)
            if self._init_depth == 0:
                self.objective = _wrap_callables(self, self.objective)
                self.constraints = _wrap_callables(self, self.constraints)

        cls.__init__ = init_and_wrap

    def __init__(self):
        if self.name is None:
            self.name = self.__class__.__name__

        if self.tags is None:
            self.tags = []

    def __repr__(self):
        return f"<{self.name}: num_dim={self.num_dim}, num_cstr={self.num_cstr}, num_fidelity={self.num_fidelity}>"

    def set_dim(self, dim):
        if "n_variable" in self.tags:
            self.num_dim = dim
            self.bounds = self.bounds[-1, :].reshape(1, 2)
            self.bounds = self.bounds.repeat(dim, axis=0)
        else:
            raise Exception("Not a variable dimension problem.")


class PymooWrapper(PymooProblem):
    def __init__(self, problem: BenchmarkProblem):

        self.prob = problem

        if self.prob.bounds is None:
            raise ValueError(
                "PymooWrapper requires defined variable bounds and currently supports only continuous optimization problems."
            )

        n_eq_constr = 0
        if hasattr(self.prob, "h_constraints"):
            n_eq_constr = len(self.prob.h_constraints)

        n_ieq_constr = 0
        if hasattr(self.prob, "constraints") and self.prob.constraints is not None:
            n_ieq_constr = len(self.prob.constraints)

        super().__init__(
            n_var=self.prob.num_dim,
            n_obj=self.prob.num_obj,
            n_eq_constr=n_eq_constr,
            n_ieq_constr=n_ieq_constr,
            xl=self.prob.bounds[:, 0],
            xu=problem.bounds[:, 1],
        )

    def _evaluate(self, x, out, *args, **kwargs):

        num_pt = x.shape[0]

        out["F"] = np.full((num_pt, self.n_obj), np.nan)

        if self.n_eq_constr > 0:
            out["H"] = np.empty((num_pt, self.n_eq_constr))

        if self.n_ieq_constr > 0:
            out["G"] = np.empty((num_pt, self.n_ieq_constr))

        for i in range(num_pt):
            if self.prob.num_fidelity > 1:
                for j in range(self.prob.num_obj):
                    out["F"][i, j] = self.prob.objective[j][-1](x[i, :]).item()

                for j in range(self.n_eq_constr):
                    out["H"][i, j] = self.prob.h_constraints[j][-1](x[i, :]).item()

                for j in range(self.n_ieq_constr):
                    out["G"][i, j] = self.prob.constraints[j][-1](x[i, :]).item()
            else:
                for j in range(self.prob.num_obj):
                    out["F"][i, j] = self.prob.objective[j](x[i, :]).item()

                for j in range(self.n_eq_constr):
                    out["H"][i, j] = self.prob.h_constraints[j](x[i, :]).item()

                for j in range(self.n_ieq_constr):
                    out["G"][i, j] = self.prob.constraints[j](x[i, :]).item()
