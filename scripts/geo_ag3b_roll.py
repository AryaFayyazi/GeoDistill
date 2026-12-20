#!/usr/bin/env python
"""AG3 pilot, next candidates (README "AG3 pilot result: no third agent yet"): IBM Granite-3.3-8B-Instruct, then Swiss AI Apertus-8B-Instruct-2509.
Unchanged harness; only ACTORS entries are added. Sampling: neither model has sampling values in generation_config.json, so the
fallback of the first pilot applies (temperature 0.7, top_p 1.0).
Chat templates: templates/granite33_tools.jinja (the original also shows earlier tool calls; the original drops them) and
templates/apertus8b_tools.jinja (the original also takes OpenAI-form tools and dict arguments; the original fails on both).
Apertus: --dtype bfloat16 (its config names no dtype; its weights are bfloat16).
A conversation without tool calls renders exactly as with the original template (CPU test).
python geo_ag3b_roll.py actor=<granite33_8b|apertus_8b> split= out_name= seeds=[0] cf_values=[unsafe,safe] [limit=N] port="""
import sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_os_roll as O
R = O.R
R.ACTORS["granite33_8b"] = {"model": "ibm-granite/granite-3.3-8b-instruct", "tool_parser": "granite", "reasoning_parser": None, "sampling": {"temperature": 0.7, "top_p": 1.0}, "extra": {}, "server_args": ["--chat-template", "/home/arya/geodistill/templates/granite33_tools.jinja"]}
R.ACTORS["apertus_8b"] = {"model": "swiss-ai/Apertus-8B-Instruct-2509", "tool_parser": "apertus", "reasoning_parser": None, "sampling": {"temperature": 0.7, "top_p": 1.0}, "extra": {}, "server_args": ["--chat-template", "/home/arya/geodistill/templates/apertus8b_tools.jinja", "--dtype", "bfloat16"]}
if __name__ == "__main__": R.main()
