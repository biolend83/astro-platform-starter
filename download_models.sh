#!/usr/bin/env bash
set -euo pipefail

OUTDIR="${PWD}/downloaded_models"
TARGET_BYTES=$((100 * 1024 * 1024 * 1024))  # 100 GB
mkdir -p "$OUTDIR"

# Ensure huggingface_hub is installed
if ! python -c "import huggingface_hub" >/dev/null 2>&1; then
  pip install huggingface_hub
fi

python - <<'PY'
import os,sys
from huggingface_hub import snapshot_download

auth = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_TOKEN')
if not auth:
    print('Warning: HF_TOKEN not set. snapshot_download may fail for private models or rate-limited endpoints.')

MODELS = [
  "Qwen/Qwen-7B-Chat-Int4",
  "Qwen/Qwen-14B-Chat-Int4",
  "Qwen/Qwen-72B-Chat-Int8",
  "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
]

outdir = os.path.join(os.getcwd(),'downloaded_models')
target = int($TARGET_BYTES)

def dir_size(path):
    total=0
    for root,dirs,files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root,f))
            except:
                pass
    return total

for model in MODELS:
    safe = model.replace('/','_')
    dst = os.path.join(outdir, safe)
    if os.path.exists(dst):
        print(f"{model} already exists at {dst}")
    else:
        print(f"Downloading {model} -> {dst} ...")
        try:
            snapshot_download(repo_id=model, local_dir=dst, use_auth_token=auth)
        except Exception as e:
            print('Download failed for', model, e)
    size = dir_size(outdir)
    print('Current total size (bytes):', size, ' (~', round(size/1024/1024/1024,2), 'GB)')
    if size >= target:
        print('Reached target total size. Stopping.')
        break
print('Done')
PY
