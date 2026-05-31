#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/download.sh
rm -rf checkpoints/sandwich checkpoints/sandwich_random checkpoints/ablation_no_pos outputs/random outputs/ablation_no_pos
rm -f outputs/sandwich_predictions.jsonl outputs/mfs_predictions.jsonl outputs/method_metadata.json scoring/scores.json scoring/baseline_scores.json tmp/paired_scores.json tmp/random_scores.json tmp/ablation_full_scores.json tmp/ablation_no_pos_scores.json
python -m data.sandwich_data --out data/processed --nltk-data data/downloads/nltk_data --max-per-pos 180 --split-strategy paired
./scripts/baseline.sh
./scripts/method.sh --base-model data/downloads/bert-base-uncased --retrieval-model data/downloads/bert-base-uncased --class-model data/downloads/bert-base-uncased --epochs 8 --batch-size 16 --max-train-pairs 50000 --max-nodes-per-class 6 --negative-ratio 1.0
python -m eval.evaluate \
  --sandwich outputs/sandwich_predictions.jsonl \
  --mfs outputs/mfs_predictions.jsonl \
  --metadata outputs/method_metadata.json \
  --experiment-name wordnet_examples_wsd \
  --out tmp/paired_scores.json
python -m eval.evaluate \
  --sandwich outputs/sandwich_predictions.jsonl \
  --mfs outputs/mfs_predictions.jsonl \
  --metadata outputs/method_metadata.json \
  --experiment-name wordnet_pos_separation_ablation \
  --method-name sandwich_wordnet \
  --out tmp/ablation_full_scores.json
python -m method.sandwich \
  --train data/processed/train.jsonl \
  --eval data/processed/eval.jsonl \
  --base-model data/downloads/bert-base-uncased \
  --retrieval-model data/downloads/bert-base-uncased \
  --class-model data/downloads/bert-base-uncased \
  --nltk-data data/downloads/nltk_data \
  --checkpoint-dir checkpoints/ablation_no_pos \
  --output outputs/ablation_no_pos/sandwich_predictions.jsonl \
  --epochs 8 \
  --batch-size 16 \
  --max-train-pairs 50000 \
  --max-nodes-per-class 6 \
  --negative-ratio 1.0 \
  --pos-separation no_pos
python -m eval.evaluate \
  --sandwich outputs/ablation_no_pos/sandwich_predictions.jsonl \
  --mfs outputs/mfs_predictions.jsonl \
  --metadata outputs/ablation_no_pos/method_metadata.json \
  --experiment-name wordnet_pos_separation_ablation \
  --method-name sandwich_no_pos_wordnet \
  --out tmp/ablation_no_pos_scores.json

python -m data.sandwich_data --out data/processed_random --nltk-data data/downloads/nltk_data --max-per-pos 180 --split-strategy random
python -m baseline.mfs --train data/processed_random/train.jsonl --eval data/processed_random/eval.jsonl --output outputs/random/mfs_predictions.jsonl
python -m method.sandwich \
  --train data/processed_random/train.jsonl \
  --eval data/processed_random/eval.jsonl \
  --base-model data/downloads/bert-base-uncased \
  --retrieval-model data/downloads/bert-base-uncased \
  --class-model data/downloads/bert-base-uncased \
  --nltk-data data/downloads/nltk_data \
  --checkpoint-dir checkpoints/sandwich_random \
  --output outputs/random/sandwich_predictions.jsonl \
  --epochs 8 \
  --batch-size 16 \
  --max-train-pairs 50000 \
  --max-nodes-per-class 6 \
  --negative-ratio 1.0
python -m eval.evaluate \
  --sandwich outputs/random/sandwich_predictions.jsonl \
  --mfs outputs/random/mfs_predictions.jsonl \
  --metadata outputs/random/method_metadata.json \
  --experiment-name wordnet_random_split_wsd \
  --out tmp/random_scores.json
python -m eval.evaluate \
  --mfs outputs/random/mfs_predictions.jsonl \
  --sandwich outputs/no_sandwich_predictions.jsonl \
  --include-mfs \
  --experiment-name wordnet_random_split_wsd \
  --out tmp/random_baseline_scores.json

python -m eval.merge_scores --out scoring/scores.json tmp/paired_scores.json tmp/random_scores.json tmp/ablation_full_scores.json tmp/ablation_no_pos_scores.json
python -m eval.merge_scores --out scoring/baseline_scores.json scoring/baseline_scores.json tmp/random_baseline_scores.json
python validate.py --compare
