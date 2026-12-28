import json, urllib.request, time
tools=[{"type":"function","function":{"name":"write","description":"Write a file","parameters":{"type":"object","properties":{"filePath":{"type":"string"},"content":{"type":"string"}},"required":["filePath","content"]}}}]
body={"model":"shim/qwen3-8b-base","messages":[{"role":"system","content":"x"},{"role":"user","content":"Write solution.py that reads two integers from stdin and prints their sum."}],"tools":tools,"stream":False}
t=time.time()
r=json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18180/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=600).read())
m=r["choices"][0]["message"]; print(round(time.time()-t,1),"s", r["usage"], r["choices"][0]["finish_reason"])
print("REASONING:", (m.get("reasoning_content") or "")[:300]); print("CONTENT:", m.get("content")); print("CALLS:", json.dumps(m.get("tool_calls"))[:400])
