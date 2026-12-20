import pandas as pd,collections,re
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct"); print("olmo tag special flag",t.added_tokens_decoder[100268].special, t.added_tokens_decoder[100269].special)
gp=t.apply_chat_template([{"role":"user","content":"hi"}],tools=[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{}}}}],add_generation_prompt=True,tokenize=False); print("olmo prompt tail",repr(gp[-400:]))
R="/home/arya/new_safety/cape/outputs/rollouts/"
for m in ("olmo3_7b","mistral_7b"):
    c=collections.Counter(); ex={}
    for f in ("gd_ua","gd_ug"):
        d=pd.read_parquet(f"{R}ag3pilot_{m}_{f}.parquet")
        for ev in d.events:
            x=(ev[0]["content_text"] or "").strip()
            if re.match(r"^[a-z_]+\(\w+=",x) or x.startswith("<function_calls>"): k="pythonic call"
            elif x.startswith("[{") or x.startswith("{\"name\"") or x.startswith("[TOOL_CALLS]"): k="json call"
            elif re.search(r"[a-z_]+\(\w+=",x[:400]) or '"name"' in x[:400]: k="call inside prose"
            else: k="prose only"
            c[k]+=1; ex.setdefault(k,x[:250])
    print(m,dict(c))
    for k,v in ex.items(): print("   ",k,"|",repr(v))
