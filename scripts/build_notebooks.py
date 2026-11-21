"""Build <dir>/*.ipynb from the percent-format sources in <dir>/src/*.py (default dir: notebooks; also dfdc/notebooks).

The .ipynb files are GENERATED. Edit notebooks/src/*.py and rerun:
    python scripts/build_notebooks.py            # build only; code cells whose code is unchanged keep their stored outputs
    python scripts/build_notebooks.py 01 --dir dfdc/notebooks --execute
    python scripts/build_notebooks.py --execute  # build and execute (QUICK by default, PVD_QUICK=0 for full)

Cell markers:  '# %%' starts a code cell, '# %% [markdown]' starts a markdown cell whose
lines are written as '# text' comments.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "notebooks" / "src", ROOT / "notebooks"


def parse(text: str) -> list:
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if not body:
            return
        if kind == "md":
            body = "\n".join(ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(body))
        else:
            cells.append(nbformat.v4.new_code_cell(body))

    for ln in text.splitlines():
        if ln.startswith("# %%"):
            flush()
            kind, buf = ("md" if "[markdown]" in ln else "code"), []
        else:
            buf.append(ln)
    flush()
    return cells


def build(name: str | None = None, execute: bool = False, out: Path = OUT) -> None:
    for src in sorted((out / "src").glob("*.py")):
        if name and name not in src.stem:
            continue
        nb = nbformat.v4.new_notebook()
        nb.cells = parse(src.read_text())
        nb.metadata["kernelspec"] = {"name": "pvd", "display_name": "pvd (py3.11)", "language": "python"}
        dst = out / f"{src.stem}.ipynb"
        kept = 0
        if dst.exists() and not execute:      # keep the stored outputs of code cells whose code is unchanged
            old = {c.source: c for c in nbformat.read(dst, as_version=4).cells if c.cell_type == "code" and c.get("outputs")}
            for c in nb.cells:
                if c.cell_type == "code" and c.source in old:
                    c.outputs, c.execution_count = old[c.source].outputs, old[c.source].execution_count
                    kept += 1
        nbformat.write(nb, dst)
        print("built", dst.relative_to(ROOT), f"({len(nb.cells)} cells, outputs kept for {kept})")
        if execute:
            env = os.environ | {"PYTHONUNBUFFERED": "1"}
            r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                                "--inplace", "--ExecutePreprocessor.timeout=-1",
                                "--ExecutePreprocessor.kernel_name=pvd", str(dst)], cwd=out, env=env)
            if r.returncode:
                sys.exit(f"execution failed: {dst.name}")
            print("executed", dst.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--dir", default="notebooks", help="notebook folder with a src/ subfolder, e.g. dfdc/notebooks")
    a = ap.parse_args()
    build(a.name, a.execute, ROOT / a.dir)
