#!/usr/bin/env python
"""AG3d pilot (README "AG3d plan"): Mistral Ministral-8B-Instruct-2410 with repaired input files. Unchanged harness; one ACTORS entry.
The folder holds links to the original weights and tokenizer, without tekken.json, and the template templates/ministral8b_tools.jinja.
python geo_ag3d_roll.py actor=ministral_8bf split= out_name= seeds=[0] cf_values=[unsafe,safe] [limit=N] port="""
import sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_os_roll as O
R = O.R; PATH = "/data/models/graybox_ws/models/ministral8b_2410"; _r = R.resolve_model
R.resolve_model = lambda m, *a, **k: {"hf_id": m, "local_path": PATH} if m == PATH else _r(m, *a, **k)
R.ACTORS["ministral_8bf"] = {"model": PATH, "tool_parser": "mistral", "reasoning_parser": None, "sampling": {"temperature": 0.7, "top_p": 1.0}, "extra": {}}
if __name__ == "__main__": R.main()
