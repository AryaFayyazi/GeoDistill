"""Zero-cost check of the API teacher path: serve an open teacher behind CAPE's OpenAI-compatible vLLM server and read the
calls ONLY through the chat API (teacher_api.py, provider=openai), then compare with that teacher's stored closed-mode reads.
python teacher_api_local.py actor=llama33_70b name=llama_api keys=<data json> ref=teacher_reads_q8uabg_llama_1w_s4.json"""
import asyncio
import importlib
import sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import teacher_api as T  # noqa: E402

kw = dict(x.split("=", 1) for x in sys.argv[1:])
srv = importlib.import_module("20_server_rollouts")
proc = srv.start_server(srv.ACTORS[kw["actor"]], 8150)
try:
    asyncio.run(T.run({"provider": "openai", "base_url": "http://127.0.0.1:8150/v1", "model": "actor", "name": kw["name"],
                       "keys": kw["keys"], "n": "4", "conc": "64"}))
finally:
    proc.terminate()
T.compare({"name": kw["name"], "ref": kw["ref"], "keys": kw["keys"]})
