#!/usr/bin/env bash
# Fetch every external artifact into data/downloads/ (idempotent).
# Estimated download size ~0.6 GB; disk use after extraction ~0.9 GB
# (plus ~0.12 GB for data/downloads/semcor_train.jsonl, built by
# python -m data.prepare_semcor).
#   * WordNet 3.0 (+ OMW 1.4) for NLTK            -> data/downloads/nltk_data
#   * SemCor training corpus, Raganato et al. 2017
#     format (public mirror in HSLCY/GlossBERT)      -> data/downloads/semcor
#   * DeBERTa-v3 xsmall / small weights             -> data/downloads/deberta-v3-*
# The dev/test WSD inputs (data/wsd/*.jsonl) are committed to git.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/downloads/nltk_data/corpora data/downloads/semcor

fetch_zip() {
  local name="$1" url="$2"
  if [ ! -e "data/downloads/nltk_data/corpora/${name}" ]; then
    curl -L --fail "$url" -o "data/downloads/${name}.zip"
    python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall('data/downloads/nltk_data/corpora')" "data/downloads/${name}.zip"
    rm -f "data/downloads/${name}.zip"
  fi
}
fetch_zip wordnet https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip
fetch_zip omw-1.4 https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/omw-1.4.zip

SEMCOR=https://raw.githubusercontent.com/HSLCY/GlossBERT/64d282d5bae75064fc1a0b35fae8b250538411ec/Training_Corpora/SemCor
for f in semcor.data.xml semcor.gold.key.txt; do
  [ -s "data/downloads/semcor/$f" ] || curl -L --fail "$SEMCOR/$f" -o "data/downloads/semcor/$f"
done

fetch_hf_model() {
  local repo="$1" out="$2"
  mkdir -p "$out"
  for f in config.json tokenizer_config.json spm.model pytorch_model.bin; do
    [ -s "$out/$f" ] || curl -L --fail "https://huggingface.co/$repo/resolve/main/$f" -o "$out/$f"
  done
}
fetch_hf_model microsoft/deberta-v3-xsmall data/downloads/deberta-v3-xsmall
fetch_hf_model microsoft/deberta-v3-small data/downloads/deberta-v3-small

# SemCor in the gym's JSON Lines format (local conversion, no download)
[ -s data/downloads/semcor_train.jsonl ] || python -m data.prepare_semcor
