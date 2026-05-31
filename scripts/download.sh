#!/usr/bin/env bash
# Estimated download size: ~450 MB if nothing is cached.
# Disk usage after extraction: ~1.4 GB, dominated by bert-base-uncased.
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
