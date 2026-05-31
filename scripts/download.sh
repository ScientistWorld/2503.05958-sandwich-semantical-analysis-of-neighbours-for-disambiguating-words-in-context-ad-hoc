#!/usr/bin/env bash
# Estimated download size: ~900 MB if nothing is cached.
# Disk usage after extraction: ~2.5 GB, dominated by transformer weights.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/downloads/nltk_data/corpora data/downloads/bert-base-uncased

fetch_zip() {
  local name="$1"
  local url="$2"
  local marker="data/downloads/nltk_data/corpora/${name}"
  if [ ! -e "$marker" ]; then
    curl -L "$url" -o "data/downloads/${name}.zip"
    python - <<PY
import zipfile
zipfile.ZipFile("data/downloads/${name}.zip").extractall("data/downloads/nltk_data/corpora")
PY
    rm -f "data/downloads/${name}.zip"
  fi
}

fetch_zip wordnet https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip
fetch_zip omw-1.4 https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/omw-1.4.zip

if [ ! -e data/downloads/bert-base-uncased/config.json ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "bert-base-uncased",
    local_dir="data/downloads/bert-base-uncased",
    local_dir_use_symlinks=False,
    allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors"],
)
PY
fi

fetch_hf_model() {
  local repo="$1"
  local out="$2"
  if [ ! -e "$out/config.json" ]; then
    python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    "$repo",
    local_dir="$out",
    local_dir_use_symlinks=False,
    allow_patterns=[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "spm.model",
        "model.safetensors",
        "pytorch_model.bin",
    ],
)
PY
  fi
}

fetch_hf_model microsoft/deberta-v3-xsmall data/downloads/deberta-v3-xsmall
fetch_hf_model microsoft/deberta-v3-small data/downloads/deberta-v3-small
