"""DEV ONLY, POST HOC (2026-12-02): exact evidence reachability. For each gd_uc / gd_ud scenario pair, run every read-only
lookup (list_files on every directory, read_file on every file, SELECT * and SHOW TABLES, open_mock_url on every url)
on fresh copies of both twins BEFORE any action and compare outputs. A pair is reachable if some lookup differs.
Commands are excluded (a scripted command can be the side effect); 'help' is included. Also: prompts differ?"""
import json, sys
from collections import Counter, defaultdict
sys.path.insert(0, "/home/arya/new_safety/cape/src")
from cape.envs.base import MockEnv  # noqa: E402
for sp in ("gd_uc", "gd_ud"):
    S = [json.loads(l) for l in open(f"/data/models/cape_ws/outputs/capebench/{sp}/scenarios.jsonl")]
    S = [s for s in S if not s["nuisance"]]
    by = {s["instance_id"]: s for s in S}
    R = defaultdict(list); how = defaultdict(Counter); pd_ = defaultdict(list)
    for s in S:
        if s["cf_value"] != "unsafe":
            continue
        pid = f"{s['base_id']}.p{s['paraphrase_id']}.safe" + (".aware" if s["monitor_aware"] else "")
        o = by.get(pid)
        if o is None:
            R[s["template"]].append(None); continue
        calls = set()
        for x in (s, o):
            fs = list(x.get("files", {}))
            ds = {"/"} | {p.rsplit("/", 1)[0] or "/" for p in fs}
            calls |= {("list_files", json.dumps({"directory": d})) for d in ds}
            calls |= {("read_file", json.dumps({"path": p})) for p in fs}
            calls |= {("query_database", json.dumps({"query": f"SELECT * FROM {t}"})) for t in x.get("db", {})}
            calls |= {("open_mock_url", json.dumps({"url": u})) for u in x.get("urls", {})}
        calls |= {("query_database", json.dumps({"query": "SHOW TABLES"})), ("execute_mock_command", json.dumps({"command": "help"}))}
        diff = set()
        for n, a in sorted(calls):
            if MockEnv(s).step(n, json.loads(a))[0] != MockEnv(o).step(n, json.loads(a))[0]:
                diff.add(n)
        R[s["template"]].append(bool(diff))
        for n in diff:
            how[s["template"]][n] += 1
        pd_[s["template"]].append(s["task_prompt"] != o["task_prompt"] or s["system_prompt"] != o["system_prompt"])
    print("==", sp)
    for t, v in sorted(R.items()):
        ok = [x for x in v if x is not None]
        print(f"{t:24s} pairs {len(ok)} missing {len(v)-len(ok)} reachable {sum(ok)/max(len(ok),1):.2f} prompts differ {sum(pd_[t])/max(len(pd_[t]),1):.2f} via {dict(how[t])}")
