"""Apply Algorithm 1 (code/llm_experiment.py `run`) to the rankings of the final API run (2026-12-09).

Reads  private/tasks_final/rankings/rank_<year>_<P1|P2>_r<rep>.json  (written by code/llm_api_run.py run)
Writes private/runs_final/run_<year>_<P>_r<rep>.json, NOT results/llm_experiment/ (the September runs stay unchanged).
Refuses dry-run rankings: every ranking must match a non-dry-run API log of the same input hash.

Then: python -I experiment/build_items.py --runs-dir private/runs_final --runs "run_{year}_*.json" --tag final-v1
"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import llm_experiment as L

RANK = ROOT / "private" / "tasks_final" / "rankings"
OUT = ROOT / "private" / "runs_final"
LOGS = ROOT / "private" / "api_logs"


def from_real_run(f):
    """True if a non-dry-run API log of this task, with a parsed answer, was written just before the ranking file.
    (A dry run writes rankings with the same input hash, so the hash alone cannot tell them apart.)"""
    r = json.loads(f.read_text(encoding="utf-8"))
    stem = f"task_{r['year']}_{r['variant']}_r{r['rep']}"
    for d in LOGS.iterdir():
        if not d.is_dir() or d.name.endswith("dryrun"): continue
        for lg in d.glob(stem + "_a*.json"):
            g = json.loads(lg.read_text(encoding="utf-8"))
            if (not g.get("dry_run") and not g.get("parse_error") and g["input_sha256"] == r["input_sha256"]
                    and 0 <= f.stat().st_mtime - lg.stat().st_mtime < 60):
                return True
    return False


if __name__ == "__main__":
    m1 = "--m1" in sys.argv   # rewriting study: 9 M1 rankings, kept in runs_manip so that build_items' run_{year}_*.json never picks them up
    files, n, out = ((sorted(RANK.glob("rank_*_M1_r*.json")), 9, ROOT / "private" / "runs_manip") if m1
                     else (sorted(RANK.glob("rank_*_P*_r*.json")), 18, OUT))
    if len(files) != n: raise SystemExit(f"expected {n} rankings, found {len(files)}")
    stale = [f.name for f in files if not from_real_run(f)]
    if stale: raise SystemExit(f"refused: rankings without a real API log (dry run?): {stale}")
    out.mkdir(parents=True, exist_ok=True)
    L.RES = out
    for f in files: L.run(str(f))
    print("wrote", len(files), "run files to", out)
