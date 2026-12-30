"""Reruns the computations that need only the distributed data. Usage: python run_all.py [--quick]   (--quick skips the enumeration of optima)
Steps that need the logged rankings of the model run only when the folder private/ is present; otherwise the shipped results/llm_final files are used."""
import os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parent; py = sys.executable
steps = [["code/verify_statements.py"], ["code/verify_statements_r2.py"], ["code/verify_L2.py"], ["code/verify_L3.py"],
         ["code/greenlight_real_data.py", "5785,5786,5787", "1" if "--quick" in sys.argv else "100", "A"], ["code/greenlight_real_data.py", "5785,5786,5787", "1", "B"],
         ["code/verify_data_pipeline.py"], ["code/fixed_lottery.py"]]
if (ROOT / "private/runs_final").exists(): steps += [["code/final_metrics.py"], ["code/order_sensitivity.py"]]
steps += [["code/make_paper_numbers.py"]]
def run(s):
    r = subprocess.run([py, *s], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    print(">>", " ".join(s), "\n" + r.stdout[-1500:] + (r.stderr[-1500:] if r.returncode else ""), flush=True)
    if r.returncode: raise RuntimeError(f"FAILED: {s}")
with ThreadPoolExecutor(4) as ex: list(ex.map(run, steps[:4]))   # the four statement checks are independent of each other and of the data
for s in steps[4:]: run(s)
print("run_all: all steps completed")
