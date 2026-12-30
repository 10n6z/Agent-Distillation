#!/bin/bash
# retrain-t: build the evaluation harness in its own folder from the distill8b one, so this run shares no output
# path, docker name or port with other runs on the host. Run once on gpu004.
#   - copied unchanged: shim, proxy, grader (grade500.py, evaluate.py, judge.py), OpenCode config, system prompt,
#     task prompt, OpenCode home template (provider package as in the distill8b runs)
#   - run_student.py: only the docker network / proxy / container names (rt-*) and the OpenCode binary path change
#   - linked read-only: training code src/, the 500 prepared problems and their workspace templates
B=/gpt-lab/long/retrain-t
D=/gpt-lab/long/distill8b
set -e
mkdir -p $B/{cfg,configs,scripts,runtime,eval/runs,logs}
cd $B
for f in student_shim.py ollama_proxy.py grade500.py evaluate.py judge.py; do cp $D/scripts/$f scripts/; done
sed -e 's/^NETWORK = "d8-internal"/NETWORK = "rt-internal"/' -e 's/^PROXY = "d8-proxy"/PROXY = "rt-proxy"/' \
    -e 's/name = f"d8-{args.runs.name}/name = f"rt-{args.runs.name}/' -e 's/"d8-prewarm"/"rt-prewarm"/' \
    -e "s#^OPENCODE_BIN = ROOT / \"opencode-1.19.6#OPENCODE_BIN = Path(\"$D\") / \"opencode-1.19.6#" \
    $D/scripts/run_student.py > scripts/run_student.py
cp $D/cfg/opencode.json cfg/
cp $D/configs/student_system_prompt.txt $D/configs/task_prompt.txt configs/
[ -e runtime/home-template ] || cp -a $D/runtime/home-template runtime/
ln -sfn $D/src src
ln -sfn $D/eval/prepared500 eval/prepared500
ln -sfn $D/eval/workspaces500 eval/workspaces500
diff $D/scripts/run_student.py scripts/run_student.py || true
sha256sum cfg/opencode.json $D/cfg/opencode.json configs/*.txt $D/configs/student_system_prompt.txt $D/configs/task_prompt.txt
