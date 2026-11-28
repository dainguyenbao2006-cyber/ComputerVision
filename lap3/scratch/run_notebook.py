"""Execute all cells in notebooks/main.ipynb in-process and save outputs."""

import base64
import io
import os
import sys
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import nbformat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

notebook_path = Path("notebooks/main.ipynb")
with open(notebook_path, "r", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

# Prepare execution environment
exec_globals = {
    "__name__": "__main__",
    "__file__": str(notebook_path.resolve()),
}

print(f"Executing {len(nb.cells)} cells in {notebook_path}...")

for idx, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue

    source = cell.source
    cell.outputs = []
    cell.execution_count = idx

    print(f"  -> Running Code Cell {idx}...", flush=True)

    # Capture stdout and stderr
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    sys.stdout = buf_out
    sys.stderr = buf_err

    # Mock plt.show to capture figure output into cell
    captured_figs = []
    def custom_show(*args, **kwargs):
        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", bbox_inches="tight", dpi=130)
            img_buf.seek(0)
            b64_data = base64.b64encode(img_buf.read()).decode("utf-8")
            captured_figs.append(b64_data)
        plt.close("all")

    old_show = plt.show
    plt.show = custom_show

    try:
        exec(source, exec_globals)
        # Flush any remaining figures
        custom_show()
    except Exception as e:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        plt.show = old_show
        print(f"ERROR in cell {idx}:\n{e}")
        import traceback
        traceback.print_exc()
        raise e
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        plt.show = old_show

    # Save stdout output
    stdout_val = buf_out.getvalue()
    if stdout_val:
        cell.outputs.append(nbformat.v4.new_output(
            output_type="stream",
            name="stdout",
            text=stdout_val
        ))

    stderr_val = buf_err.getvalue()
    if stderr_val:
        cell.outputs.append(nbformat.v4.new_output(
            output_type="stream",
            name="stderr",
            text=stderr_val
        ))

    # Save figure outputs
    for b64 in captured_figs:
        cell.outputs.append(nbformat.v4.new_output(
            output_type="display_data",
            data={
                "image/png": b64,
                "text/plain": "<Figure size ...>"
            }
        ))

with open(notebook_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"All code cells executed and saved to {notebook_path} successfully!")
