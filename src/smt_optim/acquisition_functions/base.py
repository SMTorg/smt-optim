from typing import Callable, Protocol
import numpy as np

from smt_optim.core import State

AcqFunc = Callable[[np.ndarray], np.ndarray]  # (n, d) -> (n, 1), higher is better
AcqInit = Callable[[State], AcqFunc]

# (batch_size, d) -> float, higher is better. The batch is evaluated as a whole.
BatchAcqFunc = Callable[[np.ndarray], float]


class BatchAcqInit(Protocol):
    """Initializer of a batch acquisition function.

    Called once per iteration with the current `state`. `n_samples` is the number of
    Monte-Carlo scenarios and `rng` the random generator (or seed) used to draw them;
    initializers that do not use them must still accept them.
    """

    def __call__(
        self,
        state: State,
        batch_size: int,
        n_samples: int = 512,
        rng: np.random.Generator | int | None = None,
    ) -> BatchAcqFunc: ...


def legacy_acq_init(acq_func: Callable) -> AcqInit:
    def init(state: State) -> AcqFunc:
        fmin = state.get_best_sample(ctol=0.0, scaled=True).obj[0]
        model = state.obj_models[0]

        def acq(x: np.ndarray) -> np.ndarray:
            mu = model.predict_values(x)
            s2 = model.predict_variances(x)
            return np.array(
                [[acq_func(m, v, fmin)] for m, v in zip(mu.ravel(), s2.ravel())]
            )

        return acq

    return init
