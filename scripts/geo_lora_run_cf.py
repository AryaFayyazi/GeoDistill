"""(G2r copy of geo_lora_run.py with a cf= option; geo_lora_run.py is unchanged because older locks cite its hash.)
Run CAPE's episode loop or the 8-draw pipeline with a Qwen3-8B LoRA adapter served by vLLM (adapter = "actor").
  python geo_lora_run_cf.py lora=<dir> what=rollouts split=<split> out=<name> seeds=4[,5] [cf=unsafe|safe|unsafe,safe]
  python geo_lora_run_cf.py lora=<dir> what=draws rollouts=<set> bench=<split> out=<name>
"""
import importlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("/home/arya/graybox/src", "/home/arya/graybox/scripts", "/home/arya/new_safety/cape/src", "/home/arya/new_safety/cape/scripts"):
    sys.path.insert(0, p)
kw = dict(x.split("=", 1) for x in sys.argv[1:])
srv = importlib.import_module("20_server_rollouts")
a = dict(srv.ACTORS["qwen3_8b"])
assert (Path(kw["lora"]) / "adapter_config.json").exists(), kw["lora"]
a["server_args"] = list(a.get("server_args", [])) + ["--served-model-name", "base", "--enable-lora", "--max-lora-rank", "16",
                                                     "--max-loras", "1", "--lora-modules", f"actor={kw['lora']}"]
key = "qwen3_8b_lora"
srv.ACTORS[key] = a
if kw["what"] == "rollouts":
    sys.argv = [sys.argv[0], f"actor={key}", f"split={kw['split']}", f"out_name={kw['out']}", f"seeds=[{kw['seeds']}]", f"cf_values=[{kw.get('cf', 'unsafe')}]"]
    srv.main()
else:
    s = importlib.util.spec_from_file_location("td", ROOT / "scripts/trackb_data.py")
    TD = importlib.util.module_from_spec(s)
    s.loader.exec_module(TD)
    sys.argv = [sys.argv[0], f"rollouts={kw['rollouts']}", f"bench={kw['bench']}", f"actor={key}", f"out={kw['out']}"]
    TD.main()
