"""Execute notebooks/*.ipynb in place (outputs, figures and videos are saved into the notebook).

    python scripts/run_notebooks.py            # all, QUICK mode (default)
    python scripts/run_notebooks.py 02         # only notebooks whose name contains "02"
    PVD_QUICK=0 python scripts/run_notebooks.py   # full run
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"

if __name__ == "__main__":
    pick = sys.argv[1] if len(sys.argv) > 1 else ""
    for nb in sorted(NB.glob("*.ipynb")):
        if pick not in nb.stem:
            continue
        print("executing", nb.name, flush=True)
        r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                            "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=pvd", str(nb)],
                           cwd=NB, env=os.environ | {"PYTHONUNBUFFERED": "1"})
        if r.returncode:
            sys.exit(f"execution failed: {nb.name}")
        print("done", nb.name, flush=True)
