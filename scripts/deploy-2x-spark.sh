#!/usr/bin/env bash
# deploy-2x-spark.sh — encode the actual command sequence used to bring up
# DeepSeek-V4.1-Flash-1214 EXL3 2.92bpw on two NVIDIA DGX Spark (GB10) nodes
# with MiaAI-Lab's TensorFold recipe, in a disk-safe download order.
#
# Not executed for you as a black box: it is the record of what worked, with the
# ordering that keeps the head's transient under ~310 GiB instead of ~600 GiB.
# Run the pieces on the head Spark unless commented otherwise.
set -euo pipefail

RECIPE_REPO="https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git"
RECIPE_DIR="/data/models/recipe-dsv41-1214"
MODEL_REPO="Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
ENGRAM_ID="deepseek-ai/DeepSeek-V4.1-Flash-1214"
ENGRAM_REV="1589ebaad349c28fa53ee02584ff0b48c1728522"
ENGRAM_SHARDS=(model.safetensors.index.json config.json model-00047-of-00048.safetensors model-00048-of-00048.safetensors)
MODEL_DIR="/data/models/dsv41-1214-exl3"
HF_CACHE="/data/hf-cache"          # must be writable by the invoking user
HEAD_ENGRAM="$HOME/.cache/dsv41-tensorfold/engram-1589ebaa-r0"
WORKER_ENGRAM="$HOME/.cache/dsv41-tensorfold/engram-1589ebaa-r1"
# HF venv: `python3 -m venv ~/hf-venv && ~/hf-venv/bin/pip install huggingface_hub`
HF=~/hf-venv/bin/python

echo "== 0. one-time: image + clocks (see README gotchas) =="
# sudo nvidia-smi -lgc 0,2200        # both nodes, matched clocks

echo "== 1. clone the MiaAI-Lab recipe =="
git clone "$RECIPE_REPO" "$RECIPE_DIR"
cp "$RECIPE_DIR/scripts/local.sh.example" "$RECIPE_DIR/scripts/local.sh"
cat > "$RECIPE_DIR/scripts/local.sh" <<EOF
WORKER=tsarihan@192.168.100.11     # worker over the fast rail (key-based ssh)
FABRIC_PEER=192.168.101.15         # the other CX7 rail's worker-side address
MODEL_DIR=$MODEL_DIR
WORKER_MODEL_DIR=$MODEL_DIR
HF_CACHE=$HF_CACHE
EOF
mkdir -p "$HF_CACHE"

echo "== 2. fetch Engram shards 47-48 (189 GiB) into the HF cache — BEFORE the checkpoint =="
# snapshot_download keeps the blob filenames; resume-safe.
"$HF" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    revision="1589ebaad349c28fa53ee02584ff0b48c1728522",
    allow_patterns=["model.safetensors.index.json","config.json",
                    "model-00047-of-00048.safetensors","model-00048-of-00048.safetensors"],
    cache_dir="/data/hf-cache", max_workers=8,
)
PY

echo "== 3. build the engine image early (prepare.sh will die once at MODEL_DIR; that's fine) =="
cd "$RECIPE_DIR" && ./scripts/prepare.sh || true

echo "== 4. pack per rank (mkdir the target as YOUR own user, or docker makes it root) =="
mkdir -p "$HEAD_ENGRAM"/ "$WORKER_ENGRAM"/ 2>/dev/null || true
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$HF_CACHE:/hf:ro" -v "$HEAD_ENGRAM:/out" \
  tensorfold-dsv41:dsv41-mul1-tp2-d8a2bd6625aa \
  tf-dsv41-engram-pack pack "/hf/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/$ENGRAM_REV" \
  /out --rank 0 --world 2
#   rank 1 is packed the same way; run it on the WORKER so no staging copy rides the head:
ssh tsarihan@192.168.100.11 'docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v /data/hf-cache:/hf:ro -v "$HOME/.cache/dsv41-tensorfold/engram-1589ebaa-r1:/out" \
  tensorfold-dsv41:dsv41-mul1-tp2-d8a2bd6625aa \
  tf-dsv41-engram-pack pack "/hf/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522" \
  /out --rank 1 --world 2'

echo "== 5. free the raw Engram blobs (re-downloadable; the packs replace them) =="
SNAP="$HF_CACHE/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/$ENGRAM_REV"
for f in model-00047-of-00048.safetensors model-00048-of-00048.safetensors; do
  blob=$(readlink -f "$SNAP/$f"); rm -- "$blob"; rm -- "$SNAP/$f"
done

echo "== 6. now download the 199 GiB EXL3 checkpoint to the head =="
"$HF" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw",
    local_dir="/data/models/dsv41-1214-exl3", max_workers=8)
PY

echo "== 7. prepare (skips everything already done; rsyncs checkpoint to worker over CX7) =="
cd "$RECIPE_DIR" && ./scripts/prepare.sh

echo "== 8. serve =="
./start.sh      # rank 1 + rank 0 + vision sidecar; API at http://<head>:8888/v1
# ./stop.sh to drain; ./start.sh restart to bounce
