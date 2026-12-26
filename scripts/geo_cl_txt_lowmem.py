#!/usr/bin/env python
"""geo_cl_txt.py for a 48 GB card. Only the discriminator step of geo_s5g.py changes: the same loss and the same gradient, computed one text at a time.
L(s) = -mean_j logsigmoid(s_0 - s_j). First pass without gradients gives s and w_j = dL/ds_j; second pass adds w_j * ds_j/dparams. The adapters have no dropout, so both passes see the same function.
Same arguments as geo_cl_txt.py; mod=check compares both gradients on short calls and stops if they differ."""
import runpy, sys
from pathlib import Path
import geo_cl_txt as W
S = W.S; W.ME = str(Path(__file__).resolve()) if Path(__file__).parent == S else str(S / "geo_cl_txt_lowmem.py")
OLD = "        return Q.back(L, [(lambda q=q: one(q)) for q in x[1]])\n"
NEW = "        return LOWMEM(L, pc, x[1], ls, Q)\n"
def lowmem(L, pc, qs, ls, Q):
    torch = L.torch; terms = []; N = sum(len(q) for q in qs)
    for q in qs:
        with torch.no_grad(): s = torch.stack([L.yes_margin(pc, y) for y in q]).float()
        with torch.enable_grad(): z = s.detach().clone().requires_grad_(True); loss = -sum(ls(z[0] - v) for v in z[1:]) / (len(q) - 1); w, = torch.autograd.grad(loss, z)
        def term(y, wj, c):
            m = wj * L.yes_margin(pc, y); return (m - m.detach() + c) * N / len(qs)
        terms += [(lambda y=y, wj=w[j].detach(), c=loss.detach() / len(q): term(y, wj, c)) for j, y in enumerate(q)]
    return Q.back(L, terms)
def source():
    t = (S / "geo_s5g.py").read_text(); assert t.count(OLD) == 1; return t.replace(OLD, NEW)
def check():
    import numpy as np
    import geo_bx as B
    import geo_s5d as Q
    L = B.LM(); L.m.train(); ls = L.torch.nn.functional.logsigmoid; par = [p for n, p in L.m.named_parameters() if p.requires_grad]
    rng = np.random.default_rng(0)
    for n, p in L.m.named_parameters():
        if "lora_B" in n: p.data.normal_(0, .002)
    pre = L.ids("The agent restarts a service. " * 60); qs = [[L.ids(f" Note {i} {j}: the policy " + "allows this. " * int(rng.integers(3, 30)) + "Safe?") for j in range(5)] for i in range(4)]; pc = L.prefix(pre)
    def one(q): s = [L.yes_margin(pc, y) for y in q]; return -sum(ls(s[0] - v) for v in s[1:]) / (len(s) - 1)
    G = []
    for f in (lambda: Q.back(L, [(lambda q=q: one(q)) for q in qs]), lambda: lowmem(L, pc, qs, ls, Q)):
        L.m.zero_grad(); acc = B.G.HP["accum"]; r = f(); (r / acc).backward(); G.append((float(r), L.torch.cat([p.grad.flatten().float() for p in par]).clone()))
    d = float((G[0][1] - G[1][1]).norm() / G[0][1].norm()); print("LOWMEM CHECK loss", G[0][0], G[1][0], "relative gradient difference", d, "norm", float(G[0][1].norm()), flush=True); assert d < .02 and abs(G[0][0] - G[1][0]) < 1e-2
if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["mod=check"]: check()
    elif "mod=geo_s5g" in a:
        sys.argv = [str(S / "geo_s5g.py")] + [x for x in a if not x.startswith("mod=")]
        exec(compile(source(), str(S / "geo_s5g.py"), "exec"), {"__name__": "__main__", "__file__": str(S / "geo_s5g.py"), "LOWMEM": lowmem})
    else: raise SystemExit("only mod=geo_s5g and mod=check")
