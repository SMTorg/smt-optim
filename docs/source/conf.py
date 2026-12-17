# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information


import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

from sphinx.highlighting import lexers
from pygments.lexers import PythonLexer

project = "SMT-optim"
copyright = "2026, SMT-optim contributors"
author = "O. Cordelier"
release = "0.1.3"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    # 'nbsphinx',
    "sphinx_collections",
    # 'myst_parser',
    "myst_nb",
]


autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "inherited-members": True,
    "show-inheritance": True,
}

autosummary_generate = True
add_module_names = False

napoleon_numpy_docstring = True


collections = {
    "tutorial": {
        "driver": "copy_folder",
        "source": "../examples",
    }
}


html_theme_options = {
    "show_nav_level": 2,
    # header
    "logo": {
        # "text": "SMT-optim",
        "image_light": "logo_smt-optim_light.svg",
        "image_dark": "logo_smt-optim_dark.svg",
    },
    "repository_url": "https://github.com/SMTorg/smt-optim",
    "use_repository_button": True,
}


source_suffix = {
    ".rst": "restructuredtext",
    # '.txt': 'markdown',
    ".md": "myst-nb",
    # '.ipynb': 'myst-nb',
}


templates_path = ["_templates"]
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]

html_favicon = "_static/logo_smt-optim_letters_light.svg"

nb_render_plugin = "default"

nb_render_markdown_format = "myst"
myst_enable_extensions = [
    "colon_fence",
    "dollarmath",  # enable the use of $ and $$
    "amsmath",  # enable some latex commands (e.g., align)
]

# Notebooks are not executed by default (fast local builds, stored outputs are shown).
# CI executes them with: sphinx-build -D nb_execution_mode=force ...
nb_execution_mode = "off"
nb_execution_raise_on_error = True
nb_execution_timeout = 900
nb_execution_show_tb = True
# Proof of concept: only the unconstrained and constrained notebooks are executed for now.
nb_execution_excludepatterns = [
    "_collections/tutorial/benchmarkproblems.ipynb",
    "_collections/tutorial/logging.ipynb",
    # "_collections/tutorial/postprocessing.ipynb",
    # "_collections/tutorial/multi_obj.ipynb",
    "_collections/tutorial/bisego.ipynb",
    # "benchmark_registry.ipynb",
    # "getting_started/mixed_var_optim.ipynb",
    # "getting_started/multifidelity_optim.ipynb",
]

highlight_language = "python"
pygments_style = "sphinx"
nb_merge_streams = True
nb_render_text_lexer = "python"

lexers["ipython2"] = PythonLexer()
lexers["ipython"] = PythonLexer()
lexers["ipython3"] = PythonLexer()

myst_dmath_double_inline = True

# sets mathjax v3. v4 makes vertical scrollbar appear
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"
