import json, glob, os, time, collections
B='/gpt-lab/long/distill8b/eval/runs/base'
now=time.time(); out=[]
for d in glob.glob(B+'/*/s0'):
    if os.path.exists(d+'/run.json') or not os.path.exists(d+'/events.jsonl'): continue
    age=(now-os.path.getctime(d))/60
    if age<90: continue
    ev=[json.loads(l) for l in open(d+'/events.jsonl') if l.strip().startswith('{')]
    tools=[e['part'].get('tool') for e in ev if e.get('type')=='tool_use']
    last=[]
    for e in ev[-40:]:
        if e.get('type')=='tool_use':
            st=e['part'].get('state',{}); inp=json.dumps(st.get('input',{}))[:60]
            last.append(inp)
    rep=collections.Counter(last).most_common(1)
    idle=(now-os.path.getmtime(d+'/events.jsonl'))/60
    out.append((int(age), d.split('/')[-2], len(ev), len(tools), int(idle), os.path.exists(d+'/work/solution.py'), rep[0][1] if rep else 0))
for o in sorted(out, reverse=True): print('age %d pid %s events %d tools %d idle_min %d sol %s top_repeat_last40 %d' % o)
