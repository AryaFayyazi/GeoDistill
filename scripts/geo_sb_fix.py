#!/usr/bin/env python
"""SB loader fix (README "CK result and SB loader fix"). geo_sb.py (locked, unchanged) calls geo_ck.model, which does not exist, so it
stopped before it read any gd_fd score. This wrapper adds only that loader: the folder and model name that geo_ck.stage_analyze uses."""
import runpy, sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ck as C
C.model = lambda tt, arm, s: (C.folder(tt, arm), f"{C.ADAPTER[arm]}_s{s}")
if __name__ == "__main__":
    runpy.run_path("/home/arya/geodistill/scripts/geo_sb.py", run_name="__main__")
