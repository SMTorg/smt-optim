# Contributing to SMT-optim

Help in improving SMT-optim is greatly appreciated. Here are some guidelines for contributing to this project.

## How to Contribute

1. Report bugs and request features  
   If you find a bug or have a feature request, open an issue and use the appropriate label (e.g. `bug`, `enhancement`).  
   Provide a clear description of the bug or feature.  
   Include relevant error messages and setup information needed to reproduce the issue.

2. Fork the repository

3. Create a feature branch  
   Follow conventional branch naming prefixes such as `feat/` or `fix/` (e.g. `feat/multi-objective`).

4. Make your changes  
   Implement your feature or bug fix. Ensure that new methods and classes are properly documented. Docstrings should follow the Numpydoc format. Add corresponding unit tests.

5. Run Ruff checks  
   Ensure that the code passes Ruff linting and formatting checks by running:
   `ruff check .`
   `ruff format . --check`

6. Run tests  
   Ensure that the code passes all tests. If you change the documentation or example notebooks, make sure they are clean (see [Documentation and example notebooks](#documentation-and-example-notebooks)).

7. Commit and push  
   Use the Conventional Commits format such as `feat`, `fix`, `docs`, `refactor`, or `test` (e.g. `feat: add multi-objective optimization`).

8. Create a pull request  
   Navigate to your GitHub fork and click **Compare & pull request**. Provide a clear description of your changes and reference related issues.

## Guidelines

- Avoid adding new dependencies when possible, or discuss them with the project maintainers first.

- Provide a notebook example when developing complex new features.

## Documentation and example notebooks

The documentation is built with Sphinx. Most notebooks in `docs/source/` and `examples/` are executed by CI, so the docs fail to build if a notebook breaks or stops converging.

### The notebooks must be committed clean

Most notebooks executed by CI are re-run at build time, so they must be committed **without outputs,
execution counts or editor metadata**. Before committing:

```bash
python docs/check_notebooks_clean.py          # report non-conforming notebooks
python docs/check_notebooks_clean.py --fix    # clean the notebooks in place
```

CI runs the same check first, and the docs build does not start if it fails.
Notebooks listed in `nb_execution_excludepatterns` in `docs/source/conf.py` are not executed, keep their
stored outputs, and are not checked.

Editors such as VS Code and Jupyter add a `kernelspec` entry (the local kernel name and Python version) to the notebook metadata when you open or run it. It is machine-specific, so it is stripped too. The docs build does not need it. If the check reports it, run the command with `--fix`.

### Convergence checks

Convergence checks can be added to notebooks without bloating the documentation. For example, check the convergence of an optimization run with a hidden code cell. Add a code cell tagged `remove-cell` (it runs in CI and is hidden in the docs):

```python
best = state.get_best_sample()
assert best.obj[0] < f_opt + tol, best
```

Base the threshold on the problem's true optimum plus a tolerance, and fix the random seeds, because results can differ slightly between platforms.

### Previewing the documentation

The `Build and Deploy Docs` workflow runs on pull requests. To preview the result, download the `docs-html` artifact from the pull request's workflow run, unzip it, and open `html/index.html`.

## Community

If you need help or have questions, feel free to open an issue using the `help wanted` or `question` label.

## License

By contributing, you agree that your contributions will be licensed under the project's Apache License.