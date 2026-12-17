"""Teacher answers for the open teachers: ONE prefill per question gives the model's own probabilities of yes / no / other for the one-word
answer; then N independent answers are drawn from them. Reason (README "Same-seed finding"): stage_reads sampled with one fixed seed, so every
prompt got the same random numbers. The draws here are independent over calls, questions and teachers, as with a closed API, and reproducible."""
import hashlib, json, numpy as np
def draw(P, teacher, tag, n):
    """P: key -> [[p_yes per question], [p_no per question]]. Returns key -> [[yes + 3/8], [no + 3/8]] (the format of geo_g2k.stage_reads)."""
    R = {}
    for k, (py, pn) in P.items():
        g = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{teacher}|{tag}|{n}|{k}".encode()).digest()[:8], "big"))
        py, pn = np.array(py, float), np.array(pn, float); pr = np.stack([py, pn, np.clip(1 - py - pn, 0, 1)], -1); c = g.multinomial(n, pr / pr.sum(-1, keepdims=True)); R[k] = [(c[:, 0] + .375).tolist(), (c[:, 1] + .375).tolist()]
    return R
def reads(K, teacher, n, draws, rset, bench):
    """geo_g2k.stage_reads in probability mode, then the draws; writes teacher_reads_<draws>_<teacher>.json and ..._s<n>.json"""
    K.stage_reads(teacher, draws=draws, rset=rset, bench=bench, warm=0); P = json.loads(K.reads_file(teacher, draws).read_text()); a = np.array([v for v in P.values()]); oth = 1 - a.sum(1)
    print("EXACT", teacher, draws, "calls", len(P), "questions", a.shape[2], "mean probability of another word", round(float(oth.mean()), 4), "share of cells above .5", round(float((oth > .5).mean()), 4), flush=True)
    R = draw(P, teacher, draws, n); K.reads_file(f"{teacher}_s{n}", draws).write_text(json.dumps(R)); return R
