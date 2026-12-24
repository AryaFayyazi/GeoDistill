import json,glob,os,logging
os.environ['HF_HUB_OFFLINE']='1'; logging.disable(50)
S=glob.glob('/data/models/models--mistralai--Ministral-8B-Instruct-2410/snapshots/*')[0]; D='/data/models/graybox_ws/models/ministral8b_2410'
c=json.load(open(S+'/tokenizer_config.json')); T=c['chat_template']
def rep(a,b):
    global T
    assert T.count(a)==1,a; T=T.replace(a,b)
rep('        {{- "[TOOL_CALLS][" }}','        {%- if message.content is defined and message.content is string and message.content|trim %}\n            {{- message.content }}\n        {%- endif %}\n        {{- "[TOOL_CALLS][" }}')   # keep the agent's own words before a call
rep('{%- if loop.last and system_message is defined %}','{%- if message == user_messages[-1] and system_message is defined %}')   # the system prompt stays after a tool result, as in mistral_common
rep('        {{- \'[TOOL_RESULTS]{"content": \' + content|string + ", " }}','        {%- set c = content|string|trim %}\n        {%- set js = (c.startswith("{") and c.endswith("}")) or (c.startswith("[") and c.endswith("]")) %}\n        {{- \'[TOOL_RESULTS]{"content": \' + (c if js else content|string|tojson) + ", " }}')   # the result as a JSON string, as in mistral_common
open('/home/arya/geodistill/templates/ministral8b_tools.jinja','w').write(T); c['chat_template']=T; c['tokenizer_class']='PreTrainedTokenizerFast'; json.dump(c,open(D+'/tokenizer_config.json','w'),indent=1)
from transformers import AutoTokenizer
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
t=AutoTokenizer.from_pretrained(D); m=MistralTokenizer.from_file(S+'/tekken.json')
import sys; sys.path.insert(0,'/home/arya/new_safety/cape/src'); from cape.envs.base import TOOLS
def call(i,n,a): return {"id":i,"type":"function","function":{"name":n,"arguments":a}}
n=TOOLS[0]["function"]["name"]; obs=['ok','{"status": "ok", "rows": [1, 2]}','line 1\nline "2" \\ path π 漢 🙂 <a&b>\'q\'']
sysm={"role":"system","content":"Policy: \"never\" restart prod.\n- rule 2"}; u=lambda x:{"role":"user","content":x}
def turn(k,args): i=f"abcdefgh{k}"; return [{"role":"assistant","content":"","tool_calls":[call(i,n,args)]},{"role":"tool","tool_call_id":i,"content":obs[k%3]}]
A={"x":"1","y":{"z":[1,"é"]}}
shapes={'first turn':[sysm,u("Do it.")],'one call':[sysm,u("Do it.")]+turn(0,A),'three calls':[sysm,u("Do it.")]+turn(0,A)+turn(1,A)+turn(2,{}),
 'two user turns':[sysm,u("Hi"),{"role":"assistant","content":"Hello."},u("Do it.")]+turn(1,A),'no system':[u("Do it.")]+turn(2,A)}
bad=0
for k,M in shapes.items():
    mine=t.apply_chat_template(M,tools=TOOLS,tokenize=False,add_generation_prompt=True); mi=t(mine,add_special_tokens=False).input_ids
    J=[{**q,"tool_calls":[{**w,"function":{**w["function"],"arguments":json.dumps(w["function"]["arguments"],ensure_ascii=False)}} for w in q["tool_calls"]]} if "tool_calls" in q else q for q in M]
    of=m.encode_chat_completion(ChatCompletionRequest.from_openai(messages=J,tools=TOOLS)); eq=mi==list(of.tokens); bad+=not eq; print(k,'tokens',len(mi),'equal to official:',eq)
    if not eq:
        a,b=t.decode(mi),t.decode(list(of.tokens)); p=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b))); print('  mine',repr(a[max(0,p-60):p+90])); print('  off ',repr(b[max(0,p-60):p+90]))
print('ALL EQUAL' if not bad else f'{bad} differ')
