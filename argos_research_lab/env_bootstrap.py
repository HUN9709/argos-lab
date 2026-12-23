"""Activate only the selected project and Lab's fixed tensor dependencies in a -I -S worker."""
from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys

# Import roots available from the framework interpreter. Never put its entire
# site-packages on a project worker's sys.path.
FRAMEWORK = {
    "torch": ("torch", "torchgen", "functorch"),
    "psutil": ("psutil",), "numpy": ("numpy",), "tzdata": ("tzdata",),
    "typing-extensions": ("typing_extensions",), "filelock": ("filelock",),
    "networkx": ("networkx",), "sympy": ("sympy",), "mpmath": ("mpmath",),
    "jinja2": ("jinja2",), "markupsafe": ("markupsafe",), "fsspec": ("fsspec",),
    "setuptools": ("setuptools", "pkg_resources", "_distutils_hack"),
}
ROOTS = frozenset(m for group in FRAMEWORK.values() for m in group)


def site(root, version):
    if os.name == "nt":
        return root / "Lib" / "site-packages"
    return root / "lib" / ("python" + ".".join(version.split(".")[:2])) / "site-packages"


def activate():
    """Python 3.12/3.13 normally discover pyvenv.cfg in site.py. Skip .pth execution."""
    if not (sys.flags.isolated and sys.flags.no_site):
        raise RuntimeError("project workers require isolated Python")
    root = Path(sys.executable).absolute().parents[1]
    if not (root / "pyvenv.cfg").is_file():
        raise RuntimeError("missing project venv")
    sys.prefix = sys.exec_prefix = str(root)
    local = site(root, sys.version.split()[0])
    sys.path.append(str(local))
    framework = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if framework:
        class Framework:
            @staticmethod
            def find_spec(fullname, path, target=None):
                if path is None and fullname in ROOTS:
                    return PathFinder.find_spec(fullname, [str(framework)])
                return None

        sys.meta_path.insert(sys.meta_path.index(PathFinder), Framework)
    return local, framework


def module_names(folder):
    return {file.name.split(".")[0] for file in folder.iterdir()
            if (file.is_dir() and file.name.isidentifier()) or file.suffix in {".py", ".so", ".pyd"}}
