"""Static closure of the local modules an entry file executes (no import, so no TensorFlow).

The closure follows every import statement of a file, also inside functions and `try` blocks, so it
reports a module that any branch may execute. A module is named the way Python names it from
``root``: the entry's dotted path below ``root`` decides what a relative import means, and a
top-level module (no package) has no relative imports. A name that is not a file below ``root``
(standard library, third party) is not local and is ignored.
"""

import ast
from pathlib import Path

DYNAMIC_IMPORTS = {"import_module", "__import__"}


def _module_file(root: Path, name: str):
    base = root.joinpath(*name.split("."))
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def _package_of(root: Path, path: Path) -> str:
    """The package a file belongs to: its own directory for ``__init__.py``, else the directory it is in."""
    parts = list(path.relative_to(root).with_suffix("").parts)
    return ".".join(parts[:-1])


def _has_code(path: Path) -> bool:
    """False for a package marker that holds nothing but a docstring: importing it runs no logic."""
    body = ast.parse(path.read_text(encoding="utf-8")).body
    return any(not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)) for node in body)


def _imported_names(tree: ast.AST, package: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".") if package else []
                if node.level - 1 > len(parts) or not parts:
                    continue  # a relative import that no package can satisfy: Python raises ImportError
                module = ".".join(parts[:len(parts) - (node.level - 1)] + ([node.module] if node.module else []))
            else:
                module = node.module
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)
        elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)
              and (getattr(node.func, "attr", None) or getattr(node.func, "id", None)) in DYNAMIC_IMPORTS):
            yield node.args[0].value


def local_import_closure(entry: Path, root: Path) -> set[Path]:
    """The files below ``root`` that running ``entry`` may execute, ``entry`` included."""
    entry, root = entry.resolve(), root.resolve()
    seen: set[Path] = set()
    pending = [entry]
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        package = _package_of(root, path)
        for name in _imported_names(ast.parse(path.read_text(encoding="utf-8")), package):
            parts = name.split(".")
            for length in range(1, len(parts) + 1):
                found = _module_file(root, ".".join(parts[:length]))
                if found is not None and (found.name != "__init__.py" or _has_code(found)):
                    pending.append(found.resolve())
    return seen
