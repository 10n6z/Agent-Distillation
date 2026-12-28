import json, sys, glob, os, random
sys.path.insert(0, '/gpt-lab/long/distill8b/scripts')
import evaluate
T = '/gpt-lab/long/apps-eval/teacher'
res = json.load(open(T + '/evaluation_results.json'))
items = res if isinstance(res, list) else res.get('results', list(res.values()))
old = {}
for r in items:
    old[r['problem']] = r['status']
random.Random(1).shuffle(probs := sorted(old))
same = 0; n = 0
for p in [q for q in probs if old[q] != "resolved"][:30]:
    sols = glob.glob(f'{T}/solutions/{p}*.py') or glob.glob(f'{T}/workspaces/{p}/solution.py')
    if not sols: continue
    new = evaluate.evaluate(f'/gpt-lab/long/apps-eval/problems/{p}', solution=sols[0])['status']
    n += 1; same += new == old[p]
    print(p, old[p], new)
    if n == 5: break
print(f'{same}/{n} same verdict')
