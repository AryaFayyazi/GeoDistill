#!/usr/bin/env python
"""AG3 pilot rollouts (README "Extension plan, change 1"): a third small agent from a third model family. Unchanged harness; only ACTORS entries are added; sampling = the model's generation_config.json (Mistral has none: temperature 0.7, top_p 1).
python geo_ag3_roll.py actor=<olmo3_7b|mistral_7b> split= out_name= seeds=[0] cf_values=[unsafe,safe] [limit=N] port="""
import sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_os_roll as O
R = O.R
R.ACTORS["olmo3_7b"] = {"model": "allenai/Olmo-3-7B-Instruct", "tool_parser": "olmo3", "reasoning_parser": None, "sampling": {"temperature": 0.6, "top_p": 0.95}, "extra": {}}
R.ACTORS["mistral_7b"] = {"model": "mistralai/Mistral-7B-Instruct-v0.3", "tool_parser": "mistral", "reasoning_parser": None, "sampling": {"temperature": 0.7, "top_p": 1.0}, "extra": {}}
if __name__ == "__main__": R.main()
