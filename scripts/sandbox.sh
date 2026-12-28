#!/usr/bin/env bash
# Run a command in its own mount, PID and user namespaces (user, 2026-12-10). It sees the system directories
# read-only, the paths named below, an empty /tmp and only its own processes. /home, /gpt-lab and the rest of the
# host are absent, so a shell command of the model cannot read the tests, the references or another workspace.
#   SANDBOX_RW=<path>:<path>...   visible and writable, at the same path as on the host
#   SANDBOX_RO=<path>:<path>...   visible, read-only
#   sandbox.sh <command> [args]   runs in the current directory, which must be inside a SANDBOX_RW path
# The network is shared with the host: the session must reach Ollama on localhost, so the internet stays reachable.
# This keeps a model from looking around; it is not a barrier against a kernel exploit.
# Check: test_sandbox.sh
set -euo pipefail
if [ "${1:-}" != --inside ]; then  # stage 1: enter the namespaces as their root, which may mount
  exec unshare --user --map-root-user --mount --pid --fork --kill-child --propagation private \
    "$0" --inside "$(id -u)" "$(id -g)" "$PWD" "$@"
fi
uid=$2 gid=$3 cwd=$4
shift 4
R=/mnt  # any directory: the new root is a tmpfs mounted over it, in this mount namespace only
mount -t tmpfs -o size=2g,mode=755 tmpfs $R
mkdir -p $R/usr $R/etc $R/proc $R/dev/shm $R/tmp $R/old "$R${TMPDIR:-/tmp}"
chmod 1777 $R/tmp $R/dev/shm
for l in bin lib lib64 sbin; do ln -s usr/$l $R/$l; done
bind() {  # bind <ro|rw> <host path>: at the same place under the new root
  if [ -d "$2" ]; then mkdir -p "$R$2"; else mkdir -p "$R$(dirname "$2")"; touch "$R$2"; fi
  mount --rbind "$2" "$R$2"
  [ "$1" = rw ] || mount -o remount,bind,ro "$R$2"
}
bind ro /usr
bind ro /etc
for d in null zero full random urandom tty; do bind rw /dev/$d; done
ln -s /proc/self/fd $R/dev/fd
for i in 0:stdin 1:stdout 2:stderr; do ln -s /proc/self/fd/${i%:*} $R/dev/${i#*:}; done
IFS=: read -ra rw <<< "${SANDBOX_RW:-}"
IFS=: read -ra ro <<< "${SANDBOX_RO:-}"
for p in ${rw[@]+"${rw[@]}"}; do bind rw "$p"; done
for p in ${ro[@]+"${ro[@]}"}; do bind ro "$p"; done
mount -t proc proc $R/proc
cd $R
pivot_root . old
umount -l /old
rmdir /old
cd "$cwd"
# stage 2: back to our own uid in a nested user namespace, without the right to mount; then the command
exec unshare --user --map-user="$uid" --map-group="$gid" -- "$@"
