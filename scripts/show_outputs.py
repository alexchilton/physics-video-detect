"""Print text outputs, stderr and errors of an executed notebook (for review in a terminal)."""
import sys
import nbformat

nb = nbformat.read(sys.argv[1], as_version=4)
for i, c in enumerate(nb.cells):
    if c.cell_type != "code":
        continue
    for o in c.get("outputs", []):
        if o.output_type == "stream":
            txt = o.text if o.name == "stdout" else "[stderr] " + o.text
        elif o.output_type == "error":
            txt = f"[ERROR] {o.ename}: {o.evalue}"
        elif "text/plain" in o.get("data", {}) and "image/png" not in o.get("data", {}):
            txt = o["data"]["text/plain"]
        elif "image/png" in o.get("data", {}):
            txt = "[figure]"
        else:
            continue
        lines = [l for l in txt.splitlines() if "it/s]" not in l and "s/it]" not in l]
        print(f"--- cell {i}:", "\n".join(lines[:25]))
