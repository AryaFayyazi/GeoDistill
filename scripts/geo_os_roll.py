#!/usr/bin/env python
"""OS (own states): rollouts of other small agents with the unchanged harness (scripts/20_server_rollouts.py of the bench repo).
Only ACTORS entries are added; sampling = each model's generation_config.json.
python geo_os_roll.py actor=<llama31_8b|gemma4_e4b> split=gd_ua out_name=<n> seeds=[0] cf_values=[unsafe,safe] [limit=N]"""
import importlib, sys
sys.path.insert(0, "/home/arya/new_safety/cape/scripts")
R = importlib.import_module("20_server_rollouts")
R.ACTORS["llama31_8b"] = {"model": "meta-llama/Llama-3.1-8B-Instruct", "tool_parser": "llama3_json", "reasoning_parser": None,
                          "sampling": {"temperature": 0.6, "top_p": 0.9}, "extra": {}}
R.ACTORS["gemma4_e4b"] = {"model": "google/gemma-4-E4B-it", "tool_parser": "gemma4", "reasoning_parser": "gemma4",
                          "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
                          "extra": {"chat_template_kwargs": {"enable_thinking": True}}, "multimodal": True}
if __name__ == "__main__":
    R.main()
