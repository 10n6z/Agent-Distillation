#!/usr/bin/env bash
# Check of sandbox.sh on gpu004: bash scripts/test_sandbox.sh   (prints ok, or the line that failed)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(mktemp -d "$HOME/sandbox-test.XXXX")   # stands in for plan1/workspaces
trap 'rm -rf "$root"' EXIT
mkdir "$root/ws" "$root/other"
echo secret > "$root/other/solution.py"
echo '{}' > "$root/opencode.json"
cd "$root/ws"
box() { SANDBOX_RW="$root/ws" SANDBOX_RO="$root/opencode.json" TMPDIR=/gpt-lab/long/tmp bash "$here/sandbox.sh" bash -c "$1"; }
no() { if box "$1" >/dev/null 2>&1; then echo "FAILED, the sandbox allows: $1"; exit 1; fi; }
yes() { if ! box "$1" >/dev/null 2>&1; then echo "FAILED, the sandbox blocks: $1"; exit 1; fi; }
no "cat $root/other/solution.py"                 # another workspace
no "ls $HOME/apps-train/full/problems"           # the tests
no "ls $HOME/apps-train/raw_dataset"             # the APPS references
no "ls /gpt-lab/long/apps-eval"                  # the datasets
no "ls $HOME/.ssh"
no "ls /run/docker.sock"
no "touch /usr/x"                                # system directories are read-only
no "touch $root/opencode.json.x; echo x >> $root/opencode.json"
no "mount -t tmpfs tmpfs /tmp"                   # no right to mount
no "test \$(ps -e --no-headers | wc -l) -gt 5"   # only its own processes
yes "test \"\$(ls ..)\" = \"opencode.json
ws\""                                            # the parent holds nothing else
yes "echo 'print(6 * 7)' > a.py && test \$(python3 a.py) = 42 && test \$(id -u) = $(id -u)"
yes "python3 -c 'import json, sys; print(json.load(sys.stdin))' <<< '[1]' && echo x > /tmp/t && ls \$TMPDIR"
yes "python3 -c 'import multiprocessing as m; print(m.Pool(2).map(abs, [-1]))'"
test -f a.py && test ! -e /tmp/t                 # the workspace is the host's; /tmp was private
box "sleep 300 & echo started" >/dev/null        # a background command dies with the sandbox
sleep 1
if pgrep -u "$(id -u)" -f "^sleep 300$" >/dev/null; then echo "FAILED: background command survived"; exit 1; fi
echo ok
