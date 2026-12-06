# Constraints

- Train only on SemCor (`data/downloads/semcor_train.jsonl`) and WordNet 3.0.
  The dev gold (`data/wsd/dev.jsonl`) may be used for model selection and
  tuning, never as training data. Do not obtain, reconstruct or hand-label the
  test answers, and do not fetch the evaluation benchmarks' gold keys from the
  internet.
- Predict every instance of `data/wsd/dev.jsonl` and `data/wsd/test.jsonl`
  with one of its `candidates`; the candidate inventory is fixed.
- At most 360 M parameters in total across every model the system uses at
  inference time (embeddings included; the reference uses 354 M). Ensembles
  count every member. No large language models, no external APIs, no other
  sense-annotated corpora, no pretrained WSD models.
- No wall-clock limits or time-dependent behaviour in the method; fix seeds.
- `eval/` is fixed: methods write predictions, they do not edit the scorers.
