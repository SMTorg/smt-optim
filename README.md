[![CI](https://github.com/SMTorg/smt-optim/actions/workflows/ci.yml/badge.svg)](https://github.com/SMTorg/smt-optim/actions/workflows/ci.yml)
[![Docs](https://github.com/SMTorg/smt-optim/actions/workflows/docs.yml/badge.svg)](https://smtorg.github.io/smt-optim/)
[![PyPI](https://img.shields.io/pypi/v/smt-optim.svg)](https://pypi.org/project/smt-optim/)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue.svg)](https://pypi.org/project/smt-optim/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

<div align="center">
<img src="docs/source/_static/logo_smt-optim_light.svg" alt="SMT-optim logo" width="250"></img>
</div>

# SMT-optim: A Python toolbox for Bayesian optimization in engineering design

## Introduction

SMT-optim is an open-source Python package for Bayesian optimization of expensive engineering problems, such as design optimization driven by high-fidelity simulations (CFD, structural analysis). It was developed for research applications in aircraft design and is well suited to black-box problems that offer limited exploitable structure, such as derivative information. The package supports constrained, multi-fidelity, multi-objective and batch (parallel) Bayesian optimization on mixed-variable design spaces, and ships with a benchmark library and post-processing tools for comparing solvers.

## Features at a glance

| Capability | What SMT-optim provides |
| --- | --- |
| Constrained optimization | Equality and inequality black-box constraints with lower/upper bounds (SEGO) |
| Multi-fidelity | MFSEGO (nested DoE) and VF-PI (non-nested DoE), with hierarchical and co-Kriging surrogates |
| Mixed & hierarchical variables | Continuous, integer, ordinal, categorical, conditional (decreed) and value-constrained variables through SMT's `DesignSpace` and `smt-design-space-ext` |
| Multi-objective | MO-SEGO (EHVI, MPI) and Bi-SEGO for bi-objective problems |
| Batch / parallel | qLogEI and qPGP strategies proposing several infill points per iteration |
| Exploration criteria | IVR / IMSE (integrated variance reduction) acquisition functions |
| Benchmarking | Built-in benchmark registry (constrained, multi-fidelity, multi-objective, mixed-variable, AVT-311 problems) |
| Post-processing | Convergence, data and performance profiles from logged runs |

### Focus on constrained Bayesian optimization

SMT-optim supports both equality and inequality black-box constraints. For each constraint, it builds a surrogate model and uses it during acquisition function optimization. The acquisition function can be optimized either with respect to the surrogate mean prediction or by penalizing it with the probability of feasibility. The SMT-optim interface also allows users to define both lower and upper bounds for each black-box constraint.

### Focus on multi-fidelity

SMT-optim is designed for multi-fidelity optimization with hierarchical fidelity levels to reduce computational cost. The MFSEGO acquisition strategy judiciously selects low- and high-fidelity evaluations when sampling the black-box functions. Currently, SMT-optim offers two state-of-the-art multi-fidelity frameworks: MFSEGO for nested design spaces and VF-PI for non-nested design spaces. Both frameworks can be further customized with specific acquisition functions and framework-specific parameters.

### Focus on mixed-variable and hierarchical design spaces

SMT-optim supports continuous, integer, ordinal, and categorical variables, as well as hierarchical (conditionally active / decreed) variables and value constraints through SMT's `DesignSpace` and `smt-design-space-ext` (`ConfigSpaceDesignSpaceImpl` and `AdsgDesignSpaceImpl`). It relies on SMT's hierarchical Kriging/MFK kernels (`ALG_KERNEL`, `ARC_KERNEL`) with explicit `is_acting` masks while keeping all evaluated points valid. Hierarchical design spaces are supported by `SEGO` / `MFSEGO` and `MOSEGO` with `SmtAutoModel` (see [`examples/hierarchical.ipynb`](examples/hierarchical.ipynb)); `VFPI`, `BiSEGO`, `qLogEI`, `qPGP`, `SmtGPX`, and `SmtMFCK` currently target non-hierarchical spaces.

### Focus on multi-objective

The MO-SEGO strategy handles multi-objective problems, including constrained and multi-fidelity ones, using the expected hypervolume improvement (EHVI) or the minimum probability of improvement (MPI). Bi-SEGO provides a scalarized approach for unconstrained bi-objective problems.

### Focus on batch optimization

Batch strategies propose several well-spread points per iteration, which enriches the design of experiments quickly and lends itself to parallel evaluations. The qLogEI strategy jointly optimizes a batch of points with a Monte-Carlo log expected improvement, and qPGP selects a batch from the Pareto set of two acquisition functions. Both target mono-objective, mono-fidelity, continuous problems, and qPGP also supports inequality constraints.

### Focus on a modular framework

SMT-optim is designed to be modular, allowing users to swap components such as surrogate models, acquisition strategies, and acquisition functions while maintaining a consistent overall structure that is well suited to research benchmarking. The package also offers a straightforward interface through the `minimize` function, which automatically selects an appropriate optimization framework based on the characteristics of the problem.

# Getting started

## Installation

SMT-optim requires Python 3.11 or later and can be installed directly from the [Python Package Index](https://pypi.org/project/smt-optim/):

```bash
pip install smt-optim
```

To install the development version:

```bash
git clone https://github.com/SMTorg/smt-optim.git
cd smt-optim
pip install -e ".[dev]"
```

## Quick start

The `minimize` function covers the most common use cases (EGO, SEGO, MFSEGO and VF-PI):

```python
import numpy as np
from smt_optim import minimize

def xsinx(x):
    return (x - 3.5) * np.sin((x - 3.5) / (np.pi))

bounds = np.array([
    [0, 25]
])

state = minimize([xsinx], bounds, max_iter=12, driver_kwargs={"seed": 0})

best_sample = state.get_best_sample()

print(best_sample)
```

## Modular interface

For finer control, the problem, driver and acquisition strategy can be assembled explicitly. For instance, a batch optimization with qLogEI proposing three points per iteration:

```python
import numpy as np
from smt_optim.core import ObjectiveConfig, Problem, DriverConfig, Driver
from smt_optim.surrogate_models import SmtAutoModel
from smt_optim.acquisition_strategies import qLogEI

def branin(x):
    x = np.atleast_2d(x)
    a, b, c = 1.0, 5.1 / (4 * np.pi**2), 5 / np.pi
    r, s, t = 6.0, 10.0, 1 / (8 * np.pi)
    return (a * (x[:, 1] - b * x[:, 0]**2 + c * x[:, 0] - r)**2
            + s * (1 - t) * np.cos(x[:, 0]) + s).item()

problem = Problem(
    obj_configs=[ObjectiveConfig([branin], surrogate=SmtAutoModel)],
    design_space=np.array([[-5.0, 10.0], [0.0, 15.0]]),
)

driver = Driver(
    problem,
    DriverConfig(max_iter=10, seed=0),
    qLogEI,
    strategy_kwargs={"batch_size": 3},
)

state = driver.optimize()
print(state.get_best_sample())
```

## Examples

Step-by-step tutorials are available in the documentation:

- [Unconstrained optimization](https://smtorg.github.io/smt-optim/getting_started/unconstrained_optim.html)
- [Constrained optimization](https://smtorg.github.io/smt-optim/getting_started/constrained_optim.html)
- [Multi-fidelity optimization](https://smtorg.github.io/smt-optim/getting_started/multifidelity_optim.html)
- [Mixed variable optimization](https://smtorg.github.io/smt-optim/getting_started/mixed_var_optim.html)

More advanced notebooks (EGO, SEGO, MFSEGO, VF-PI, hierarchical, multi-objective, batch optimization, IMSE, benchmark problems, logging and post-processing) are in the [`examples/`](examples/) folder and in the *Advanced features* section of the documentation.

## Package structure

| Module | Content |
| --- | --- |
| `smt_optim.minimize` | High-level entry point |
| `smt_optim.core` | `Problem`, `ObjectiveConfig`, `ConstraintConfig`, `DriverConfig`, `Driver`, `State` |
| `smt_optim.acquisition_strategies` | `MFSEGO`, `VFPI`, `MOSEGO`, `BiSEGO`, `qLogEI`, `qPGP` |
| `smt_optim.acquisition_functions` | EI, log-EI, PI, log-PI, EHVI, MPI, IVR, qLogEI, ... |
| `smt_optim.surrogate_models` | Wrappers around SMT models: `SmtAutoModel`, `SmtGPX`, `SmtMFCK` |
| `smt_optim.benchmarks` | Benchmark problems and registry |
| `smt_optim.postprocessing` | `load_data`, convergence, data and performance profiles |

# Documentation

The documentation, including the full API reference and the benchmark registry, is available online:

[SMT-optim documentation](https://smtorg.github.io/smt-optim/)

# Contributing

Contributions are welcome! Please read the [contributing guidelines](CONTRIBUTING.md) before opening an issue or a pull request.

# Cite us

To cite SMT-optim:

```bibtex
@techreport{cordelier_etal_2026,
    author      = {Cordelier, Oihan and Diouane, Youssef and Bartoli, Nathalie and Laurendeau, Eric},
    title       = {Multi-fidelity approaches for general constrained Bayesian optimization with application to aircraft design},
    institution = {{GERAD}},
    year        = 2026,
    type        = {Cahier du GERAD},
    number      = {G-2026-17},
    address     = {Montr\'eal, QC, Canada},
    doi         = {10.48550/arXiv.2603.28987}
}
```
```bibtex
@inproceedings{cordelier_etal_2025,
    author      = {Cordelier, Oihan and Diouane, Youssef and Bartoli, Nathalie and Laurendeau, Eric},
    title       = {{Multi-Fidelity Constrained Bayesian Optimization with Application to Aircraft Wing Design}},
    booktitle   = {{AIAA AVIATION FORUM AND ASCEND 2025}},
    year        = {2025},
    address     = {Las Vegas, Nevada},
    month       = jul,
    publisher   = {American Institute of Aeronautics and Astronautics},
    doi         = {10.2514/6.2025-3474}
}
```

# License

Copyright 2026 SMT-optim contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
