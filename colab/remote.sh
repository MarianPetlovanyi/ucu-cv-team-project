#!/usr/bin/env bash
# Run this project on a Google Colab VM through the `colab` CLI (pip/uv tool: google-colab-cli).
#
#   colab/remote.sh new [GPU]           create the session (default GPU: L4; T4 also works)
#   colab/remote.sh sync                upload src/ scripts/ splits/ results/ to /content/proj
#   colab/remote.sh start NAME CMD...   run CMD in the background on the VM, log to /content/proj/logs/NAME.log
#   colab/remote.sh log NAME [CHARS]    print the end of a log
#   colab/remote.sh fetch               download /content/proj/results into ./results
#   colab/remote.sh fetch_cache         download cached features + logits into ./cache (~200 MB)
#   colab/remote.sh fetch_ckpt TAG...    download fine-tuned checkpoints into ./cache/ckpt
#   colab/remote.sh stop                release the VM (always do this: idle VMs burn compute units)
#
# Session name: $COLAB_SESSION (default "dtd").
set -euo pipefail
S=${COLAB_SESSION:-dtd}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
R=/content/proj
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

py() {  # run python code (stdin) in the session's kernel
  timeout $(( ${TIMEOUT:-300} + 60 )) colab exec -s "$S" --timeout "${TIMEOUT:-300}" 2>&1 | grep -v -e '^\[colab\]' -e 'new version' -e "colab update" -e 'silence this' || true
}

case "${1:-}" in
  new)
    colab new -s "$S" --gpu "${2:-L4}"
    py <<'EOF'
import subprocess; print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -g | head -2; python -c 'import torch,transformers,timm,datasets;print(torch.__version__,transformers.__version__,timm.__version__,datasets.__version__)'", shell=True, capture_output=True, text=True).stdout)
EOF
    ;;
  sync)
    (cd "$ROOT" && tar czf "$TMP/proj.tgz" --exclude='__pycache__' src scripts splits results requirements.txt)
    colab upload -s "$S" "$TMP/proj.tgz" /content/proj.tgz 2>&1 | grep -v '^\[colab\]' || true
    py <<EOF
import tarfile, os
os.makedirs("$R/logs", exist_ok=True)
tarfile.open("/content/proj.tgz").extractall("$R", filter="data")
print(sorted(os.listdir("$R")))
EOF
    ;;
  start)
    name=$2; shift 2
    cmd="$*"
    py <<EOF
import subprocess, os
env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
log = open("$R/logs/$name.log", "w")
p = subprocess.Popen("""$cmd""", shell=True, cwd="$R", stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
open("$R/logs/$name.pid", "w").write(str(p.pid))
print("started", p.pid, """$cmd""")
EOF
    ;;
  log)
    py <<EOF
import os
s = open("$R/logs/$2.log", errors="replace").read()
print(s[-${3:-3000}:])
pid = int(open("$R/logs/$2.pid").read())
try:
    os.kill(pid, 0); alive = True
    try:
        alive = os.waitpid(pid, os.WNOHANG) == (0, 0)  # reaps a finished child (zombie)
    except ChildProcessError:
        pass  # not our child (kernel restarted); kill(0) succeeded so it is still running
except ProcessLookupError:
    alive = False
print("--- RUNNING" if alive else "--- FINISHED")
EOF
    ;;
  fetch)
    py <<EOF
import tarfile
with tarfile.open("/content/results.tgz", "w:gz") as t:
    t.add("$R/results", arcname="results")
    t.add("$R/logs", arcname="results/logs")
print("ok")
EOF
    colab download -s "$S" /content/results.tgz "$TMP/results.tgz" 2>&1 | grep -v '^\[colab\]' || true
    tar xzf "$TMP/results.tgz" -C "$ROOT"
    echo "fetched into $ROOT/results"
    ;;
  fetch_cache)
    py <<EOF
import tarfile
with tarfile.open("/content/cache.tgz", "w:gz") as t:
    for d in ("features", "logits"):
        t.add("$R/cache/" + d, arcname="cache/" + d)
print("ok")
EOF
    colab download -s "$S" /content/cache.tgz "$TMP/cache.tgz" 2>&1 | grep -v '^\[colab\]' || true
    tar xzf "$TMP/cache.tgz" -C "$ROOT"
    ;;
  fetch_ckpt)
    shift
    mkdir -p "$ROOT/cache/ckpt"
    for tag in "$@"; do
      colab download -s "$S" "$R/cache/ckpt/$tag.pt" "$ROOT/cache/ckpt/$tag.pt" 2>&1 | grep -v '^\[colab\]' || true
    done
    ls -la "$ROOT/cache/ckpt"
    ;;
  stop)
    colab stop -s "$S"
    ;;
  *)
    sed -n '2,13p' "$0"; exit 1 ;;
esac
