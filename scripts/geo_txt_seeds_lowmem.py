#!/usr/bin/env python
"""Seeds 1 and 2 of the GAD student of Claude Haiku 5.5 on a 48 GB card. Runs geo_txt_seeds.py (unchanged) with the teacher name and the read suites of geo_cl_txt.py.
One change, the published one of geo_cl_txt_lowmem.py: the discriminator step computes the same loss and gradient one text at a time.
python geo_txt_seeds_lowmem.py seed=1 stage=sft|gad tt=cl | read|readvr tt=cl arm=gad4 | mod=dry (no GPU: checks the sources and the commands)"""
import sys
from pathlib import Path
import geo_cl_txt_lowmem as M  # noqa: E402
W, S = M.W, M.S; W.ME = str(S / "geo_txt_seeds_lowmem.py")
g = {"__name__": "txt_seeds_lowmem", "__file__": str(S / "geo_txt_seeds.py")}; exec(compile((S / "geo_txt_seeds.py").read_text(), g["__file__"], "exec"), g); _load = g["load"]
def load(name, seed, rep=()):
    m = _load(name, seed, list(rep) + ([(M.OLD, M.NEW)] if name == "geo_s5g" else [])); m.LOWMEM = M.lowmem; return m
g["load"] = load
def dry():
    import inspect
    D = load("geo_s5d", 1); src = (S / "geo_s5g.py").read_text(); A = load("geo_s5g", 1, [("seed=1000 + r", "seed=1000 + r + 100")]); assert A.Q is D and A.SEED == D.SEED == 1 and src.count(M.OLD) == 1
    assert "LOWMEM" in A.disc.__code__.co_consts[[type(c).__name__ == "code" and c.co_name == "loss" for c in A.disc.__code__.co_consts].index(True)].co_names; assert A.LOWMEM is M.lowmem and A.B.TEACH["cl"] == "claude_haiku55"
    assert A.start("cl").name == "lora_g3c_geo_s1" and D.S5.SUITES == tuple(D.S5.SP) + ("tsb",), (A.start("cl"), D.S5.SUITES)
    seen = []; W._run = lambda cmd, *a, **k: seen.append(cmd); g["subprocess"].run([sys.executable, str(S / "geo_txt_seeds.py"), "seed=1", "stage=_step", "name=_roll", "tt=cl", "lr=5e-06", "r=-1"], check=True); assert seen[0][1:3] == [W.ME, "mod=geo_txt_seeds"], seen; print("DRY OK", seen[0][1:], inspect.signature(M.lowmem))
if __name__ == "__main__":
    if sys.argv[1:] == ["mod=dry"]: dry()
    else: g["main"](dict(x.split("=", 1) for x in sys.argv[1:] if not x.startswith("mod=")))
