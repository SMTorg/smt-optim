"""Check that the notebooks executed during the docs build are clean.

A notebook executed by CI must be committed without outputs, execution counts or
editor metadata (it is re-executed at build time). The notebook metadata (kernelspec,
language_info) is stripped too, as it depends on the local environment. Notebooks excluded from execution
through ``nb_execution_excludepatterns`` in ``docs/source/conf.py`` keep their stored
outputs and are ignored.

Usage:
    python docs/check_notebooks_clean.py          # report, exit 1 if not clean
    python docs/check_notebooks_clean.py --fix    # clean the notebooks in place
"""

import argparse
import ast
import json
import sys
from pathlib import Path, PurePosixPath

DOCS_DIR = Path(__file__).resolve().parent
SOURCE_DIR = DOCS_DIR / "source"
CONF_PATH = SOURCE_DIR / "conf.py"

# sphinx_collections copies ../examples into source/_collections/tutorial at build time
COLLECTIONS = {DOCS_DIR.parent / "examples": "_collections/tutorial"}

ALLOWED_NOTEBOOK_METADATA: set[str] = set()
ALLOWED_CELL_METADATA = {"tags"}


def read_exclude_patterns() -> list[str]:
    """Read ``nb_execution_excludepatterns`` from conf.py without importing it."""
    tree = ast.parse(CONF_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "nb_execution_excludepatterns"
                ):
                    return list(ast.literal_eval(node.value))
    return []


def is_excluded(doc_path: str, patterns: list[str]) -> bool:
    # same matching as myst-nb: right-anchored match on the notebook path
    return any(PurePosixPath(doc_path).match(pattern) for pattern in patterns)


def find_executed_notebooks() -> list[tuple[Path, str]]:
    patterns = read_exclude_patterns()
    candidates = [
        (path, path.relative_to(SOURCE_DIR).as_posix())
        for path in SOURCE_DIR.rglob("*.ipynb")
        if not path.relative_to(SOURCE_DIR).parts[0].startswith("_")
        and ".ipynb_checkpoints" not in path.parts
    ]
    for folder, target in COLLECTIONS.items():
        candidates += [
            (path, f"{target}/{path.relative_to(folder).as_posix()}")
            for path in folder.rglob("*.ipynb")
            if ".ipynb_checkpoints" not in path.parts
        ]
    return sorted(
        (path, doc) for path, doc in candidates if not is_excluded(doc, patterns)
    )


def find_issues(nb: dict) -> list[str]:
    issues = []
    extra = set(nb.get("metadata", {})) - ALLOWED_NOTEBOOK_METADATA
    if extra:
        issues.append(f"notebook metadata: {sorted(extra)}")

    for i, cell in enumerate(nb.get("cells", [])):
        extra = set(cell.get("metadata", {})) - ALLOWED_CELL_METADATA
        if extra:
            issues.append(f"cell {i}: metadata {sorted(extra)}")
        if cell.get("cell_type") == "code":
            if cell.get("outputs"):
                issues.append(f"cell {i}: has outputs")
            if cell.get("execution_count") is not None:
                issues.append(f"cell {i}: has an execution count")
    return issues


def clean(nb: dict) -> None:
    nb["metadata"] = {
        k: v
        for k, v in nb.get("metadata", {}).items()
        if k in ALLOWED_NOTEBOOK_METADATA
    }
    for cell in nb.get("cells", []):
        cell["metadata"] = {
            k: v
            for k, v in cell.get("metadata", {}).items()
            if k in ALLOWED_CELL_METADATA
        }
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fix", action="store_true", help="clean notebooks in place")
    args = parser.parse_args()

    failed = False
    for path, doc in find_executed_notebooks():
        raw = path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        issues = find_issues(nb)
        if not issues:
            continue

        if args.fix:
            clean(nb)
            newline = "\r\n" if "\r\n" in raw else "\n"
            text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
            path.write_text(text.replace("\n", newline), encoding="utf-8", newline="")
            print(f"cleaned {path}")
            continue

        failed = True
        rel = path.relative_to(DOCS_DIR.parent).as_posix()
        print(f"::error file={rel}::notebook is executed in CI but is not clean")
        shown = issues[:5]
        for issue in shown:
            print(f"  {rel}: {issue}")
        if len(issues) > len(shown):
            print(f"  {rel}: ... and {len(issues) - len(shown)} more")

    if failed:
        print("\nRun `python docs/check_notebooks_clean.py --fix` to clean them.")
        return 1
    print("All executed notebooks are clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
