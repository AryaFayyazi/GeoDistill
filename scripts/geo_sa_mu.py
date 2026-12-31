#!/usr/bin/env python
"""SA (README "SA plan, change 2"): builds the one-word labels of Muse-Glimmer-30B from its saved answers (sa_word_muse_1w.json). The function word of geo_sa_teach.py (2057104e6b2dcbb9), unchanged but for its last check:
there a call counted as answered when ONE ask gives yes or no with probability above .5 for all five questions; here when the up to FOUR asks of the method do. No model runs.
python geo_sa_mu.py"""
import hashlib, inspect, sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_sa_teach as M
assert hashlib.sha256(open(M.__file__, "rb").read()).hexdigest()[:16] == "2057104e6b2dcbb9"; assert M.pfile("mu").exists()
OLD = "assert (oth < .5).all(1).mean() >= .9,"; NEW = "four = 1 - np.clip(oth, 0, 1) ** 4; print('SA FOUR ASKS', tt, 'share of calls with an answer', float((four > .5).all(1).mean().round(4)), 'mean chance per question', four.mean(0).round(4).tolist(), flush=True); assert (four > .5).all(1).mean() >= .9,"
s = inspect.getsource(M.word); assert s.count(OLD) == 1; exec(s.replace(OLD, NEW), M.__dict__); M.word("mu")
