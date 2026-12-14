#!/usr/bin/env python
"""POST HOC robustness (2026-12-09; review W4): the same family + seed hierarchical bootstrap as posthoc_hier_boot.py, for the CL
students (teacher Claude Haiku 5.5, claude_haiku55). Code reused unchanged (posthoc_hier_boot.run); new rng seed 9961."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import posthoc_hier_boot as H  # noqa: E402

if __name__ == "__main__":
    R = {"claude_haiku55": H.run("claude_haiku55", np.random.default_rng(9961))}
    Path("/home/arya/geodistill/results/posthoc_hier_boot_cl.json").write_text(json.dumps(R, indent=1))
