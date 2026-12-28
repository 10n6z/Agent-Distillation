import json, collections, glob, os, time
B='/gpt-lab/long/distill8b'
rows=[json.loads(l) for l in open(B+'/eval/shim_requests.jsonl')]
print('requests', len(rows), collections.Counter(r['status'] for r in rows))
rec=rows[-1000:]
print('last1000', collections.Counter(r['status'] for r in rec), 'mean gen', sum(r['n_gen'] for r in rec)//len(rec), 'prompt>48k', sum(r['n_prompt']>48000 for r in rec))
secs=sorted(json.load(open(p))['seconds'] for p in glob.glob(B+'/eval/runs/base/*/s0/run.json'))
print('done secs median', secs[len(secs)//2], 'max', max(secs))
now=time.time(); ages=[]
for d in glob.glob(B+'/eval/runs/base/*/s0'):
    if not os.path.exists(d+'/run.json') and os.path.exists(d+'/events.jsonl'):
        ages.append(int((now-os.path.getctime(d))/60))
print('running ages min', sorted(ages))
