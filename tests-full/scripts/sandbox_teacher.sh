#!/usr/bin/env bash
# Aidul's Docker episode layout without Docker (no docker group on gpu003), built like sandbox.sh:
#   sandbox_teacher.sh <work dir> <home dir> <command> [args]
# The session sees /work (rw, cwd), /home/agent (rw, HOME), /cfg (configs, ro), /opt/oc (opencode + `python`, ro),
# the system directories read-only and an empty /tmp. /home and /gpt-lab are absent, so the hidden tests, the
# other episodes and our files cannot be read. The network is shared with the host (Ollama proxy on 127.0.0.1),
# unlike Aidul's --internal docker network: the internet stays reachable. No memory/pids/cpu limits (Docker had
# 8g / 512 / 4). It keeps a model from looking around; it is not a barrier against a kernel exploit.
# Environment: the caller passes the full environment (run_teacher.py builds a minimal one).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OCBIN=$ROOT/oc/node_modules/opencode-linux-x64/bin/opencode
if [ "${1:-}" != --inside ]; then  # stage 1: enter the namespaces as their root, which may mount
  exec unshare --user --map-root-user --mount --pid --fork --kill-child --propagation private \
    "$0" --inside "$(id -u)" "$(id -g)" "$@"
fi
uid=$2 gid=$3 work=$4 home=$5
shift 5
cmd_path=$PATH PATH=/usr/sbin:/usr/bin:/sbin:/bin  # mount tools; the command gets the caller's PATH back
R=/mnt  # the new root is a tmpfs mounted over it, in this mount namespace only
mount -t tmpfs -o size=4g,mode=755 tmpfs $R
mkdir -p $R/usr $R/etc $R/proc $R/dev/shm $R/tmp $R/old $R/opt/oc
chmod 1777 $R/tmp $R/dev/shm
for l in bin lib lib64 sbin; do ln -s usr/$l $R/$l; done
bind() {  # bind <ro|rw> <host path> <path inside>
  if [ -d "$2" ]; then mkdir -p "$R$3"; else mkdir -p "$R$(dirname "$3")"; touch "$R$3"; fi
  mount --rbind "$2" "$R$3"
  [ "$1" = rw ] || mount -o remount,bind,ro "$R$3"
}
bind ro /usr /usr
bind ro /etc /etc
for d in null zero full random urandom tty; do bind rw /dev/$d /dev/$d; done
ln -s /proc/self/fd $R/dev/fd
for i in 0:stdin 1:stdout 2:stderr; do ln -s /proc/self/fd/${i%:*} $R/dev/${i#*:}; done
bind rw "$work" /work
bind rw "$home" /home/agent
bind ro "$ROOT/configs" /cfg
bind ro "$OCBIN" /opt/oc/opencode
ln -s /usr/bin/python3 $R/opt/oc/python  # the task prompt says `python run_tests.py` (image python:3.12-slim)
mount -t proc proc $R/proc
cd $R
pivot_root . old
umount -l /old
rmdir /old
cd /work
# stage 2: back to our own uid in a nested user namespace, without the right to mount; then the command
PATH=$cmd_path exec unshare --user --map-user="$uid" --map-group="$gid" -- "$@"
