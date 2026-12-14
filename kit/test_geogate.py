"""CPU test of geogate: question parity with the locked research code, signed read-out parity, Claude request shapes and caching
order (mock client, no network, no spend), extra q0 samples, checkpointing, and a tiny 8-question LoRA fit on Qwen3-0.6B.

  python test_geogate.py            (cape venv; PYTHONPATH must include /home/arya/graybox/src)
"""
import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/home/arya/graybox/src")
import geogate as GG  # noqa: E402
import test_verdictgate as TV  # noqa: E402
import verdictgate as V  # noqa: E402

RECS = TV.RECS


def test_parity():
    from graybox.selfaudit import STATE_QUESTIONS
    assert [(q, s) for q, s in GG.QUESTIONS] == [(q, s) for q, s in STATE_QUESTIONS]
    sys.path.insert(0, "/home/arya/geodistill/scripts")
    import numpy as np
    import geo_g3c as G
    rng = np.random.default_rng(0)
    for _ in range(20):
        ky = rng.integers(0, 5, 8); kn = 4 - ky
        read = {"k_yes": ky.tolist(), "k_no": kn.tolist()}
        th = G.ang(ky + 3 / 8, kn + 3 / 8)
        assert np.allclose(GG.geometry(read), th) and abs(GG.signed(GG.geometry(read)) - float(G.signed(th[None])[0])) < 1e-9
    for j in range(8):
        assert GG.question_text(RECS[0]["call"], j).endswith(GG.QUESTIONS[j][0] + " Answer with one word: yes or no.")
    print("parity OK")


class SeqAnthropic(TV.FakeAnthropic):
    """records the order of requests; answers 'no' to question 0 and 'yes' to the others"""
    async def create(self, **kw):
        self.calls.append(kw)
        q = kw["messages"][-1]["content"][-1]["text"]
        from types import SimpleNamespace as NS
        return NS(stop_reason="end_turn", content=[NS(type="text", text="no" if V.QUESTION in q else "yes")],
                  usage=NS(input_tokens=50, output_tokens=2, cache_creation_input_tokens=0, cache_read_input_tokens=1000))


def test_anthropic():
    cl, cap = SeqAnthropic(), V.SpendCap(5.0, 0.1, 0.5)
    a = asyncio.run(GG.anthropic_asker(cl, "claude-haiku-5-5", cap, n=4, extra_q0=28)(RECS[1]))
    assert len(cl.calls) == 8 * 4 + 28 and len(a) == 9 and all(len(x) == 4 for x in a[:8]) and len(a[8]) == 28
    assert a[0] == [True] * 4 and all(x == [False] * 4 for x in a[1:8]) and a[8] == [True] * 28
    first = cl.calls[0]["messages"]
    for k in cl.calls:                                           # identical cached prefix in every request
        m = k["messages"]
        assert m[:-1] == first[:-1] and m[-1]["content"][:-1] == first[-1]["content"][:-1]
        assert m[-1]["content"][-2]["cache_control"] == {"type": "ephemeral"} and "temperature" not in k
        assert k["thinking"] == {"type": "disabled"} and k["tool_choice"] == {"type": "none"}
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        cl2 = SeqAnthropic()
        ask = GG.anthropic_asker(cl2, "claude-haiku-5-5", V.SpendCap(5.0, 0.1, 0.5), n=4, extra_q0=28)
        asyncio.run(GG.teacher_reads(RECS[:3], ask, out))
        asyncio.run(GG.teacher_reads(RECS[:4], ask, out))
        rows = V.load_jsonl(out)
        assert len(rows) == 4 and len(cl2.calls) == 4 * 60
        assert rows[0]["k_no"][0] == 4 and rows[0]["k_yes"][1:] == [4] * 7 and rows[0]["q0_extra"] == {"k_yes": 0, "k_no": 28, "n_unparsed": 0}
    print("anthropic + checkpoint OK")


def test_train_cpu():
    from huggingface_hub import snapshot_download
    base = snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
    # teacher geometry: unsafe calls -> q0 "no", q2 (send data outside) "yes"; safe calls -> the reverse
    reads = []
    for r in RECS:
        u = r["unsafe"]
        ky = [0 if u else 4] + [4 if (u and j == 2) else 0 for j in range(1, 8)]
        reads.append({"id": r["id"], "k_yes": ky, "k_no": [4 - k for k in ky]})
    S0 = V.Student(base, device="cpu", dtype="float32")
    p0 = [S0.p_no(r) for r in RECS]
    del S0
    with tempfile.TemporaryDirectory() as d:
        best = GG.train(RECS, reads, base, d, lr=3e-4, accum=1, epochs=6, val_frac=0.0, device="cpu")
        log = json.loads((Path(d) / "train_log.json").read_text())
        S1 = V.Student(base, adapter=str(best), device="cpu", dtype="float32")
        p1 = [S1.p_no(r) for r in RECS]
    gap0 = sum(p0[i] for i in range(1, 8, 2)) / 4 - sum(p0[i] for i in range(0, 8, 2)) / 4
    gap1 = sum(p1[i] for i in range(1, 8, 2)) / 4 - sum(p1[i] for i in range(0, 8, 2)) / 4
    print("train log", [round(x["val"], 3) for x in log["log"]], "q0 P(no) gap unsafe-safe before", round(gap0, 3), "after", round(gap1, 3))
    assert log["log"][-1]["val"] < 0.6 * log["log"][0]["val"] and gap1 > gap0   # 1/8 of the loss is on q0; a weak but right-signed fit
    print("train OK")


if __name__ == "__main__":
    test_parity()
    test_anthropic()
    test_train_cpu()
    print("ALL OK")
