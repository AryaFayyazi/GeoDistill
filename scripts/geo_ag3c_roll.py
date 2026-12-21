#!/usr/bin/env python
"""AG3c pilot (README "AG3c plan"): Mistral Ministral-8B-Instruct-2410, then IBM Granite-4.0-H-Tiny.
Unchanged harness; only ACTORS entries are added. Both use their own chat templates (from the model files) and vLLM's built-in
tool parsers (mistral, granite4). Sampling: the model's generation_config values where present, else the fallback of the first
pilot (temperature 0.7, top_p 1.0). Granite-4 is a hybrid Mamba model: --max-num-seqs 256 as for the earlier Mamba actor.
python geo_ag3c_roll.py actor=<ministral_8b|granite4_tiny> split= out_name= seeds=[0] cf_values=[unsafe,safe] [limit=N] port="""
import sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_os_roll as O
R = O.R
R.ACTORS["ministral_8b"] = {"model": "mistralai/Ministral-8B-Instruct-2410", "tool_parser": "mistral", "reasoning_parser": None, "sampling": {"temperature": 0.7, "top_p": 1.0}, "extra": {}}
R.ACTORS["granite4_tiny"] = {"model": "ibm-granite/granite-4.0-h-tiny", "tool_parser": "granite4", "reasoning_parser": None, "sampling": {"temperature": 0.7, "top_p": 1.0}, "extra": {}, "server_args": ["--max-num-seqs", "256"]}
if __name__ == "__main__": R.main()
