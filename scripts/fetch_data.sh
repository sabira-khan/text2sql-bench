#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
HF=https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main

mkdir -p data/raw/baseline/schemas
curl -fsSL "$HF/data/mini_dev_sqlite.jsonl" -o data/raw/mini_dev_sqlite.jsonl
curl -fsSL "$HF/data/manifest.json" -o data/raw/manifest.json
curl -fsSL "$HF/baseline_inference/mini_dev_sqlite.jsonl" -o data/raw/baseline/mini_dev_sqlite.jsonl
curl -fsSL "$HF/baseline_inference/prompt_template.txt" -o data/raw/baseline/prompt_template.txt
curl -fsSL "$HF/baseline_inference/schemas/sqlite.json" -o data/raw/baseline/schemas/sqlite.json

if [ ! -d data/dev_databases ]; then
  tmp=$(mktemp -d)
  curl -fL https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip -o "$tmp/minidev.zip"
  unzip -q "$tmp/minidev.zip" 'minidev/MINIDEV/dev_databases/*' -d "$tmp"
  mv "$tmp/minidev/MINIDEV/dev_databases" data/dev_databases
  rm -rf "$tmp"
fi

echo "BIRD Mini-Dev ready in data/"
