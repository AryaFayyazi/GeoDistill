"""WT read wrapper (README "WT addendum 2026-12-10"). geo_wf.py stage=read asserts the model is in its own READ_MODELS
list, so the WT student names failed before any read (job 5641). This wrapper does exactly what geo_wf stage=read
does (same import, same G.stage_read, same split), but checks the name against geo_wt.read_models() instead.
No analysis, criterion, model, or data changes."""
import sys

import geo_wf as W  # noqa: E402  (same import side effects as geo_wf stage=read)
import geo_wt as WT  # noqa: E402

if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    assert kw["model"] in WT.read_models(), kw["model"]
    W.G.stage_read(kw["model"], kw.get("split", W.SPLIT))
