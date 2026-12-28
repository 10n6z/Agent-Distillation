import json, glob, sys
rec = json.loads(open('/gpt-lab/long/distill8b/data/opencode_trajectory_train.jsonl').readline())
train = {t['function']['name']: t for t in rec['tools']}
files = sorted(glob.glob('/gpt-lab/long/distill8b/runtime/student-proxy-logs/tools/*'))
print(files[-3:])
sent = json.load(open(files[-1]))
sent = sent if isinstance(sent, list) else sent.get('tools', sent)
sent = {t['function']['name']: t for t in sent}
print('names train', sorted(train), 'sent', sorted(sent))
for n in train:
    print(n, 'IDENTICAL' if train[n] == sent.get(n) else 'DIFFERENT')
    if train[n] != sent.get(n):
        print('  train:', json.dumps(train[n])[:400]); print('  sent :', json.dumps(sent.get(n))[:400])
