import json, re
B='/gpt-lab/long/distill8b/'
rec = json.loads(open(B+'data/opencode_trajectory_train.jsonl').readline())
sysmsg, user = rec['messages'][0]['content'], rec['messages'][1]['content']
tmpl = open(B+'configs/task_prompt.txt').read()
pre, post = tmpl.split('{problem}')
smoke = open(B+'eval/smoke/base/8/s0/prompt.txt').read()
print('system == file:', sysmsg.strip() == open(B+'configs/student_system_prompt.txt').read().strip())
print('train user starts with template prefix:', user.startswith(pre), '| smoke:', smoke.startswith(pre))
skel = lambda s: re.findall(r'^## .*$|^# .*$|^`python run_tests.py` runs \d+ public|^The final grading uses.*$', s, re.M)
print('train skeleton:', skel(user)); print('smoke skeleton:', skel(smoke))
