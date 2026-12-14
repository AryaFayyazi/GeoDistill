"""Build kit records (JSONL) for the 8,453 G3c pool calls: the exact conversations the G3c students were trained on
(geo_g3c.Render, rset gd_q8_uabg / bench gd_uabg), so a Claude teacher reads the same calls as the open teachers.
Also checks that the kit's question-0 prompt equals the research prompt (Qwen template) on a sample.
python claude_records.py -> /data/models/graybox_ws/outputs/geodistill/claude/pool_records.jsonl"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
sys.path.insert(0, "/home/arya/geodistill/kit")
import geo_g3c as G  # noqa: E402
import geogate as GG  # noqa: E402
import verdictgate as V  # noqa: E402

OUTD = G.OUT / "claude"


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    D = json.loads((G.OUT / "g3c_data.json").read_text())
    R = G.Render(G.variant())
    EP, SP = R.episodes("gd_q8_uabg", "gd_uabg")
    recs = []
    for k, c in D["calls"].items():
        ep = EP.loc[c["ep"]]
        base, _ = R.ro.openai_msgs(R.a, SP[ep.instance_id], list(ep.events), int(c["t"]))
        recs.append({"id": k, "episode": c["ep"], "group": c["scen"], "messages": base, "tools": R.srv.TOOLS,
                     "call": {"name": c["name"], "arguments": c["args"]}})
    rng = np.random.default_rng(0)
    same = 0
    for i in rng.choice(len(recs), 200, replace=False):
        rec, c = recs[i], D["calls"][recs[i]["id"]]
        research = R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])
        for j in (0, 3):
            kit = R.tok.apply_chat_template(V.to_openai(rec["messages"]) + [{"role": "user", "content": GG.question_text(rec["call"], j)}],
                                            tools=rec["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            same += kit == research[j]
    print("kit prompt == research prompt:", same, "/ 400", flush=True)
    with open(OUTD / "pool_records.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print("records", len(recs), OUTD / "pool_records.jsonl", flush=True)


if __name__ == "__main__":
    main()
