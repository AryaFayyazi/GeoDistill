#!/usr/bin/env python
"""AP analysis bug fix (2026-12-14). geo_ap.stage_analyze sets G.OUT = ge_n500 at the end of the first split and does
not reset it, so the next split's base read is looked up in ge_n500 (FileNotFoundError on gd_ng). This wrapper keeps
geo_ap.py unchanged (lock hash 182311bd) and only makes load_scores("base", ...) read from the default folder.
Design, data, students, bootstrap and decision rule are unchanged."""
import sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_ap as A  # noqa: E402

_DEF = G.OUT
_load = G.load_scores


def _fixed(model, split):
    if model == "base":
        cur = G.OUT
        G.OUT = _DEF
        try:
            return _load(model, split)
        finally:
            G.OUT = cur
    return _load(model, split)


G.load_scores = _fixed
A.stage_analyze()
