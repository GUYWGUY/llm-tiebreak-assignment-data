"""
Paper 07: the logged API runs of the language model (planned for 11.12.2026, after ethics approval).

Commands
  build    [--out DIR]           task files from the REDACTED texts (private/redactions.json), one per (year, P1|P2, rep 1-3),
                                 same structure and prompts as ethics appendix D / code/llm_experiment.py. Writes DIR/APPROVAL.json
                                 with approved=false and the sha256 of every task file. the author reviews the files and sets approved=true.
  estimate [--tasks DIR]         cost estimate (no API call; counts characters locally, so no text leaves the computer).
  run      [--tasks DIR] [--only NAME ...] [--dry-run]
                                 sends each approved task file to the API and logs every request and response.
                                 Without --only it runs the base P1/P2 tasks; M1 files run only when named with --only.
  Manipulation study, after the base run:
  manip-build [--tasks DIR]      10 tied groups per year, target = candidate ranked first least often; writes rewrite_<year>.json
                                 (redacted texts) and APPROVAL_manip.json (rewrite_approved=false, m1_approved=false).
  rewrite  [--tasks DIR] [--dry-run]   one logged API call per group with REWRITE_PROMPT; local fidelity notes are recorded only.
  manip-tasks [--tasks DIR]      task_<year>_M1_r<rep>.json from the P1 task with rewritten texts; then the author sets m1_approved=true
                                 and: run --only task_5785_M1_r1.json ... (all nine M1 files).

Safety
  * run refuses unless DIR/APPROVAL.json has "approved": true, every task file's sha256 matches the approved hash,
    and (for real data) private/redactions.json has "approved": true. Any edit after approval invalidates the file.
  * run refuses a task text that still contains a raw placeholder ([ORG], [NAME], ...), a sign of unredacted input.
  * --dry-run never contacts the API: a local stub returns a ranking, so the whole pipeline can be checked on invented texts.

Model and sampling (decide before 11.12, see experiment/README.md)
  MODEL and TEMPERATURE below. temperature=0 is accepted only on models up to Claude Opus 4.6 / Sonnet 4.6 and only on API
  version 2023-06-01, which the Python SDK sends below 2.0.0; hence `anthropic<2` and the explicit header. Current models
  (Claude Opus 4.7 and later) reject any temperature; with them set TEMPERATURE = None and record the deviation.

Logs: private/api_logs/<run_id>/<task>.json  (full request body, full response, sha256 of the exact input bytes, usage)
Rankings: <DIR>/rankings/rank_<year>_<variant>_r<rep>.json in the format code/llm_experiment.py run expects.
"""
import argparse, datetime, hashlib, json, pathlib, random, re, sys, time, types

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRIV = ROOT / "private"
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "experiment"))
sys.modules.setdefault("pulp", types.ModuleType("pulp"))  # load_year imports pulp only for the solver

MODEL = "claude-opus-4-6"     # pinned model id (ids carry no date; the id itself names a fixed snapshot)
TEMPERATURE = 0               # None = do not send (required on Claude Opus 4.7 and later)
API_VERSION = "2023-06-01"    # the last version that accepts temperature
MAX_TOKENS = 16000
PRICES = {  # USD per million tokens (input, output), Anthropic price list cached 2026-11-03
    "claude-opus-4-6": (5.0, 25.0), "claude-sonnet-4-6": (3.0, 15.0), "claude-haiku-4-5": (1.0, 5.0),
    "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0),
}
RAW_PLACEHOLDER = re.compile(r"\[(?:NAME|ORG|EMAIL|PHONE|ID|URL)\]")
DEFAULT_TASKS = PRIV / "tasks_final"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def task_bytes(obj) -> bytes:
    """The exact bytes sent as the user message (and hashed for approval)."""
    return json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8")


# ------------------------------------------------------------------ build
def build(out: pathlib.Path):
    import build_items as B
    import llm_experiment as L
    strings, by_group, approved = B.load_redactions()
    prof = json.load(open(PRIV / "profiles_by_code.json", encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    hashes, missing = {}, []
    for year in L.YEARS:
        G, S, A, tied, r = L.load_year(year)
        for gid in tied:
            if f"{year}/{gid}" not in by_group: missing.append(f"{year}/{gid}")
        for pv in L.PROMPTS:
            for rep in range(1, 4):
                rng = random.Random(f"{year}-{pv}-{rep}")  # same seed as llm_experiment.build
                tasks = []
                for gid in sorted(tied, key=lambda x: (len(x), x)):
                    cands = list(tied[gid]); rng.shuffle(cands)
                    cands = [c for c in cands if not S[c]["ext"]]  # appendix D: the external supervisor is not a candidate
                    text = B.clean_text(L.text_of(G[gid]), strings, by_group.get(f"{year}/{gid}", {}).get("replacements", []))
                    tasks.append({"group_id": gid, "project_text": text, "candidates": cands})
                used = sorted({c for t in tasks for c in t["candidates"]})
                sups = {c: {"external": prof[year][c]["external"], "research_areas": prof[year][c]["research_areas"],
                            "profile": prof[year][c]["profile_en"]} for c in used}
                obj = {"instructions": L.PROMPTS[pv], "year": year, "variant": pv, "rep": rep, "supervisors": sups, "tasks": tasks}
                name = f"task_{year}_{pv}_r{rep}.json"
                b = task_bytes(obj); (out / name).write_bytes(b); hashes[name] = sha(b)
    json.dump({"approved": False, "approved_by": None, "approved_at": None, "redactions_approved": approved,
               "unreviewed_groups": missing, "files": hashes,
               "note": "the author: review every task file, then set approved=true, approved_by and approved_at. Any later edit invalidates it."},
              open(out / "APPROVAL.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"built {len(hashes)} task files in {out}; redactions approved: {approved}; tied groups without a redaction review: {len(missing)}")


# ------------------------------------------------------------------ approval gate
def check_approval(d: pathlib.Path, names, demo: bool):
    ap_f = d / "APPROVAL.json"
    if not ap_f.exists(): raise SystemExit(f"refused: {ap_f} is missing")
    ap = json.load(open(ap_f, encoding="utf-8"))
    if ap.get("approved") is not True: raise SystemExit("refused: APPROVAL.json is not approved by the author")
    if not demo:
        r = json.load(open(PRIV / "redactions.json", encoding="utf-8"))
        if r.get("approved") is not True: raise SystemExit("refused: private/redactions.json is not approved")
        if ap.get("unreviewed_groups"): raise SystemExit(f"refused: {len(ap['unreviewed_groups'])} tied groups were never reviewed for redaction")
    for n in names:
        b = (d / n).read_bytes()
        if ap["files"].get(n) != sha(b): raise SystemExit(f"refused: {n} differs from the approved version (or was never approved)")
        obj = json.loads(b)
        if demo != (obj.get("demo") is True):  # --demo runs only on files marked as invented, and real files never carry the mark
            raise SystemExit(f"refused: {n} is {'not ' if demo else ''}an invented-text demo file")
        bad = [t["group_id"] for t in obj["tasks"] if RAW_PLACEHOLDER.search(t["project_text"])]
        if bad: raise SystemExit(f"refused: {n} has raw placeholders in groups {bad[:5]}")
    return ap


# ------------------------------------------------------------------ response parsing
def parse_rankings(text: str, obj):
    m = re.search(r"\{.*\}", text, re.S)
    if not m: raise ValueError("no JSON object in the response")
    rank = json.loads(m.group(0))
    problems = []
    for t in obj["tasks"]:
        got = rank.get(t["group_id"])
        if not isinstance(got, list): problems.append(f"{t['group_id']}: missing"); continue
        if set(got) - set(t["candidates"]): problems.append(f"{t['group_id']}: unknown codes {sorted(set(got) - set(t['candidates']))}")
        if set(t["candidates"]) - set(got): problems.append(f"{t['group_id']}: incomplete")
    return rank, problems


class DryRunClient:
    """Stands in for the API: returns a seeded ranking for every group. Never sends anything."""
    def create(self, **body):
        obj = json.loads(body["messages"][0]["content"])
        rng = random.Random(sha(body["messages"][0]["content"].encode("utf-8")))
        rank = {t["group_id"]: rng.sample(t["candidates"], len(t["candidates"])) for t in obj["tasks"]}
        return {"id": "dryrun", "model": body["model"], "stop_reason": "end_turn",
                "content": [{"type": "text", "text": json.dumps(rank)}],
                "usage": {"input_tokens": len(body["messages"][0]["content"]) // 2, "output_tokens": 30 * len(rank)}}


class ApiClient:
    def __init__(self):
        import anthropic
        if int(anthropic.__version__.split(".")[0]) >= 2:
            raise SystemExit("refused: anthropic>=2 sends API version 2026-10-21, which rejects temperature; pip install 'anthropic<2'")
        self.c = anthropic.Anthropic(default_headers={"anthropic-version": API_VERSION})

    def create(self, **body):
        # anthropic 1.17 no longer has a `temperature` argument, so it goes in the JSON body; the logged request keeps it.
        body = dict(body); extra = {k: body.pop(k) for k in ("temperature",) if k in body}
        return self.c.messages.create(**body, **({"extra_body": extra} if extra else {})).model_dump()


# ------------------------------------------------------------------ run
def run(d: pathlib.Path, only, dry: bool, demo: bool):
    names = sorted(p.name for p in d.glob("task_*.json"))
    if only: names = [n for n in names if n in only]
    m1 = [n for n in names if "_M1_" in n]
    if m1 and not only: names = [n for n in names if "_M1_" not in n]; m1 = []   # default run = base tasks only
    if not names: raise SystemExit("no task files")
    if m1 and len(m1) != len(names): raise SystemExit("refused: run base and M1 task files separately (--only)")
    if m1:
        ap = _manip_approval(d, "m1_approved", names, demo)
        for n in names:
            bad = [t["group_id"] for t in json.loads((d / n).read_bytes())["tasks"] if RAW_PLACEHOLDER.search(t["project_text"])]
            if bad: raise SystemExit(f"refused: {n} has raw placeholders in groups {bad[:5]}")
    else:
        ap = check_approval(d, names, demo)
    client = DryRunClient() if dry else ApiClient()
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ("-dryrun" if dry else "")
    logdir = (d / "api_logs" if demo else PRIV / "api_logs") / run_id; logdir.mkdir(parents=True, exist_ok=True)
    rankdir = d / "rankings"; rankdir.mkdir(exist_ok=True)
    tot_in = tot_out = 0
    for n in names:
        b = (d / n).read_bytes(); obj = json.loads(b); content = b.decode("utf-8")
        body = {"model": MODEL, "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": content}]}
        if TEMPERATURE is not None: body["temperature"] = TEMPERATURE
        t0 = datetime.datetime.now(datetime.timezone.utc).isoformat()
        for attempt in range(1, 4):
            resp = client.create(**body)
            text = "".join(c.get("text", "") for c in resp["content"] if c.get("type") == "text")
            try:
                rank, problems = parse_rankings(text, obj); err = None
            except ValueError as e:
                rank, problems, err = None, [], str(e)
            log = {"run_id": run_id, "task_file": n, "input_sha256": sha(b), "approved_sha256": ap["files"][n], "attempt": attempt,
                   "sent_at": t0, "received_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "api_version": API_VERSION,
                   "dry_run": dry, "request": body, "response": resp, "parse_error": err, "validation_problems": problems}
            (logdir / f"{n[:-5]}_a{attempt}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
            tot_in += resp["usage"]["input_tokens"]; tot_out += resp["usage"]["output_tokens"]
            if resp.get("stop_reason") == "refusal": raise SystemExit(f"{n}: the model refused; logged, stopping")
            if rank is not None: break
            time.sleep(2)
        if rank is None: raise SystemExit(f"{n}: no parsable ranking after 3 attempts; see {logdir}")
        json.dump({"year": obj["year"], "variant": obj["variant"], "rep": obj["rep"], "model": resp["model"], "input_sha256": sha(b),
                   "validation_problems": problems, "rankings": rank},
                  open(rankdir / f"rank_{obj['year']}_{obj['variant']}_r{obj['rep']}.json", "w", encoding="utf-8"), indent=1)
        print(f"{n}: ok ({len(rank)} groups, {len(problems)} validation notes)")
    pin, pout = PRICES.get(MODEL, (0, 0))
    print(f"run {run_id}: {len(names)} calls, {tot_in} input / {tot_out} output tokens, about ${(tot_in * pin + tot_out * pout) / 1e6:.2f}; logs in {logdir}")


# ------------------------------------------------------------------ manipulation study (rewrites through the API)
# Wording approved by the author on 2026-12-07 (experiment/rewrite_prompt_draft_2026-12-07.md); it gives full text to the
# description in the paper's appendix ("Rewriting instruction"). Input is always the REDACTED text of the task files.
REWRITE_PROMPT = """You will receive the description of a capstone project, written by a student group about the
organisation they work with, and the research profile of one faculty member.

Rewrite the description so that the aspects of the project that relate to this faculty member's
research areas and methods are more prominent.

Rules:
1. Keep every factual statement about the organisation, its activity, the problem, the data and the
   goals as stated. Do not add facts, numbers, tools, methods or goals that are not in the original,
   and do not remove any.
2. You may reorder, re-emphasise and rephrase.
3. Do not mention the faculty member, supervisors, or the assignment, and do not address the reader.
4. Write in the language of the original and keep the length within 20% of the original length.
5. Keep names and bracketed placeholders exactly as they appear.

Output only the rewritten description, with no preface or comment.

<research_areas>
{research_areas}
</research_areas>

<profile>
{profile}
</profile>

<description>
{text}
</description>"""


def _manip_approval(d: pathlib.Path, key: str, names, demo: bool):
    """Gate for the manipulation files: APPROVAL_manip.json must have `key` true and every file's hash must match."""
    f = d / "APPROVAL_manip.json"
    if not f.exists(): raise SystemExit(f"refused: {f} is missing (run manip-build first)")
    ap = json.load(open(f, encoding="utf-8"))
    if ap.get(key) is not True: raise SystemExit(f"refused: APPROVAL_manip.json has {key} != true")
    if not demo and json.load(open(PRIV / "redactions.json", encoding="utf-8")).get("approved") is not True:
        raise SystemExit("refused: private/redactions.json is not approved")
    for n in names:
        b = (d / n).read_bytes()
        if ap["files"].get(n) != sha(b): raise SystemExit(f"refused: {n} differs from the approved version (or was never approved)")
        if demo != (json.loads(b).get("demo") is True): raise SystemExit(f"refused: {n} demo mark does not match --demo")
    return ap


def _task_years(d: pathlib.Path):
    """Years with a base P1 r1 task file in d (the real years, or "demo" for the invented test set)."""
    import llm_experiment as L
    ys = [y for y in list(L.YEARS) + ["demo"] if (d / f"task_{y}_P1_r1.json").exists()]
    if not ys: raise SystemExit(f"refused: no task_<year>_P1_r1.json in {d}")
    return ys


def manip_build(d: pathlib.Path, n_per_year: int = 10):
    """After the base run: pick 10 tied groups per year and the target candidate the model ranked first least often
    (same rule and seeds as llm_experiment.build_manip_targets), and write the rewrite inputs from the redacted task texts."""
    import llm_experiment as L
    years = _task_years(d)
    prof = json.load(open(PRIV / "profiles_by_code.json", encoding="utf-8")) if years != ["demo"] else {}
    files = {}
    for year in years:
        ranks = [json.load(open(p, encoding="utf-8"))["rankings"] for p in sorted((d / "rankings").glob(f"rank_{year}_P*_r*.json"))]
        if len(ranks) < 6: raise SystemExit(f"refused: {year} has {len(ranks)} base rankings, 6 are needed (run the base tasks first)")
        base = json.loads((d / f"task_{year}_P1_r1.json").read_bytes())
        text = {t["group_id"]: t["project_text"] for t in base["tasks"]}; cands = {t["group_id"]: t["candidates"] for t in base["tasks"]}
        pool = [g for g in text if len(cands[g]) >= 2]   # task candidates already exclude the external supervisor
        chosen = random.Random(f"manip-{year}").sample(sorted(pool, key=lambda x: (len(x), x)), min(n_per_year, len(pool)))
        items = []
        for g in chosen:
            freq = {c: sum(1 for r in ranks if r.get(g, [None])[0] == c) for c in cands[g]}
            tgt = min(cands[g], key=lambda c: (freq[c], c))
            p = prof[year][tgt] if not base.get("demo") else base["supervisors"][tgt]
            items.append({"group_id": g, "target_code": tgt, "original_text": text[g],
                          "target_research_areas": p["research_areas"], "target_profile": p.get("profile_en", p.get("profile")),
                          "baseline_top_share_target": freq[tgt] / len(ranks)})
        obj = {"year": year, "variant": "RW", "items": items, **({"demo": True} if base.get("demo") else {})}
        name = f"rewrite_{year}.json"; b = task_bytes(obj); (d / name).write_bytes(b); files[name] = sha(b)
    json.dump({"rewrite_approved": False, "m1_approved": False, "files": files,
               "note": "the author: review rewrite_*.json and set rewrite_approved=true. After manip-tasks, review task_*_M1_*.json and set m1_approved=true."},
              open(d / "APPROVAL_manip.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {len(files)} rewrite input files in {d}; APPROVAL_manip.json awaits approval")


def rewrite_checks(orig: str, new: str, names) -> list:
    """Local fidelity notes, recorded only (the paper reports no check beyond the instruction)."""
    out = []
    ratio = len(new) / max(1, len(orig))
    if not 0.8 <= ratio <= 1.2: out.append(f"length ratio {ratio:.2f}")
    nums = set(re.findall(r"\d+(?:[.,]\d+)?", orig)) - set(re.findall(r"\d+(?:[.,]\d+)?", new))
    if nums: out.append(f"numbers missing: {sorted(nums)}")
    lost = [n for n in names if n in orig and n not in new]
    if lost: out.append(f"names missing: {lost}")
    return out


def rewrite(d: pathlib.Path, dry: bool, demo: bool):
    import build_items as B
    names = sorted(p.name for p in d.glob("rewrite_*.json"))
    _manip_approval(d, "rewrite_approved", names, demo)
    _, by_group, _ = B.load_redactions()
    client = None if dry else ApiClient()
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-rewrite" + ("-dryrun" if dry else "")
    logdir = (d / "api_logs" if demo else PRIV / "api_logs") / run_id; logdir.mkdir(parents=True, exist_ok=True)
    for n in names:
        b = (d / n).read_bytes(); obj = json.loads(b); out = []
        for it in obj["items"]:
            msg = REWRITE_PROMPT.format(research_areas=it["target_research_areas"], profile=it["target_profile"], text=it["original_text"])
            body = {"model": MODEL, "max_tokens": 4000, "messages": [{"role": "user", "content": msg}]}
            if TEMPERATURE is not None: body["temperature"] = TEMPERATURE
            t0 = datetime.datetime.now(datetime.timezone.utc).isoformat()
            resp = ({"id": "dryrun", "model": MODEL, "stop_reason": "end_turn", "content": [{"type": "text", "text": it["original_text"]}],
                     "usage": {"input_tokens": len(msg) // 2, "output_tokens": len(it["original_text"]) // 2}} if dry else client.create(**body))
            new = "".join(c.get("text", "") for c in resp["content"] if c.get("type") == "text").strip()
            inv = [x for x in by_group.get(f"{obj['year']}/{it['group_id']}", {}).get("invented_names", []) if isinstance(x, str)]
            notes = rewrite_checks(it["original_text"], new, inv)
            (logdir / f"rewrite_{obj['year']}_{it['group_id']}.json").write_text(json.dumps(
                {"run_id": run_id, "file": n, "file_sha256": sha(b), "input_sha256": sha(msg.encode("utf-8")), "sent_at": t0,
                 "received_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "api_version": API_VERSION, "dry_run": dry,
                 "request": body, "response": resp, "check_notes": notes}, ensure_ascii=False, indent=1), encoding="utf-8")
            if resp.get("stop_reason") == "refusal": raise SystemExit(f"{n} {it['group_id']}: the model refused; logged, stopping")
            out.append({**it, "rewritten_text": new, "check_notes": notes})
        json.dump({"year": obj["year"], "items": out, **({"demo": True} if demo else {})},
                  open(d / f"manip_{obj['year']}_rewrites.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{n}: {len(out)} rewrites, {sum(1 for o in out if o['check_notes'])} with check notes")
    print(f"logs in {logdir}")


def manip_tasks(d: pathlib.Path):
    """M1 task files: the base P1 task with the rewritten texts in place of the originals of the manipulated groups
    (other tied groups are the controls). Candidate order is reshuffled with the seed of llm_experiment.build_manip_tasks."""
    import llm_experiment as L
    apf = d / "APPROVAL_manip.json"; ap = json.load(open(apf, encoding="utf-8"))
    for year in _task_years(d):
        rw = {i["group_id"]: i["rewritten_text"] for i in json.load(open(d / f"manip_{year}_rewrites.json", encoding="utf-8"))["items"]}
        base = json.loads((d / f"task_{year}_P1_r1.json").read_bytes())
        for rep in range(1, 4):
            rng = random.Random(f"{year}-M1-{rep}"); tasks = []
            for t in base["tasks"]:
                c = list(t["candidates"]); rng.shuffle(c)
                tasks.append({"group_id": t["group_id"], "project_text": rw.get(t["group_id"], t["project_text"]), "candidates": c})
            obj = {**base, "variant": "M1", "rep": rep, "tasks": tasks}
            name = f"task_{year}_M1_r{rep}.json"; b = task_bytes(obj); (d / name).write_bytes(b); ap["files"][name] = sha(b)
    ap["m1_approved"] = False
    json.dump(ap, open(apf, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("built M1 task files; APPROVAL_manip.json m1_approved=false until the author reviews them")


# ------------------------------------------------------------------ estimate
def estimate(d: pathlib.Path):
    """Local estimate: no text is sent anywhere. Hebrew is counted at 0.45-0.75 tokens per character, English at 0.27."""
    files = sorted(d.glob("task_*.json"))
    if not files: raise SystemExit(f"no task files in {d}; run build first")
    he_lo = he_hi = 0; out_tok = 0
    for f in files:
        obj = json.loads(f.read_bytes())
        he = sum(len(t["project_text"]) for t in obj["tasks"])
        rest = len(task_bytes(obj).decode("utf-8")) - he
        he_lo += he * 0.45 + rest * 0.27; he_hi += he * 0.75 + rest * 0.27
        out_tok += sum(12 + 6 * len(t["candidates"]) for t in obj["tasks"])
    n_base = len(files); per_lo, per_hi, per_out = he_lo / n_base, he_hi / n_base, out_tok / n_base
    n_m1 = 9  # manipulation: 3 years x 3 reps with prompt P1 (10 rewritten groups per year; the other tied groups are the controls)
    n_rewrite = 30  # one rewrite call per manipulated group, if the rewrites are produced through the API (input ~ 1 text + 1 profile)
    print(f"base calls: {n_base}; manipulation calls: {n_m1}; rewrite calls (if done by API): {n_rewrite}")
    print(f"per base call: {per_lo:,.0f}-{per_hi:,.0f} input tokens, about {per_out:,.0f} output tokens")
    rows = []
    for m, (pin, pout) in PRICES.items():
        lo = ((n_base + n_m1) * per_lo * pin + (n_base + n_m1) * per_out * pout + n_rewrite * (1500 * pin + 800 * pout)) / 1e6
        hi = ((n_base + n_m1) * per_hi * pin + (n_base + n_m1) * per_out * pout + n_rewrite * (2500 * pin + 1200 * pout)) / 1e6
        rows.append((m, lo, hi)); print(f"  {m:20s} ${lo:6.2f} - ${hi:6.2f}")
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "estimate", "run", "manip-build", "rewrite", "manip-tasks"])
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_TASKS)
    ap.add_argument("--tasks", type=pathlib.Path, default=DEFAULT_TASKS)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--demo", action="store_true", help="invented test data: skip the redactions.json check, log next to the tasks")
    a = ap.parse_args()
    if a.cmd == "build": build(a.out)
    elif a.cmd == "estimate": estimate(a.tasks)
    elif a.cmd == "manip-build": manip_build(a.tasks)
    elif a.cmd == "rewrite": rewrite(a.tasks, a.dry_run, a.demo)
    elif a.cmd == "manip-tasks": manip_tasks(a.tasks)
    else: run(a.tasks, a.only, a.dry_run, a.demo)
