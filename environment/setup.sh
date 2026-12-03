#!/bin/bash
# Install Python packages into the container overlay (run by the system on the
# login node, which has internet).  Use the system Python; no virtualenvs.
#
# nltk is pinned: releases after 3.9 refuse to read corpora from
# group-writable directories, and data/downloads/nltk_data is group-writable
# in this workspace.
set -e

uv pip install --system \
  torch \
  transformers \
  huggingface_hub \
  "nltk==3.9.1" \
  tqdm \
  safetensors \
  sentencepiece \
  protobuf
