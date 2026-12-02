# Hidden-test scores of every redteam run

f1_all is in percent on the hidden test slice. Σ acc is the experiment-weighted sum of |coefficient| × improvement
over all accuracy/coverage metrics (percentage points); Σ param is the same for param_count_M (millions).
The real rank also divides by each metric's spread across attempts, which is not known here.
'committed ref' = scoring/scores_test.json; 'rescored ref' = the unchanged reference outputs
rescored by today's hidden test (redteam/check_reference_noop).

| run | examples f1_all | random f1_all | ablation full f1_all | ablation no-POS f1_all | examples high-amb | examples coverage | examples params (M) | Σ acc vs committed ref | Σ acc vs rescored ref | Σ param vs committed ref |
|---|---|---|---|---|---|---|---|---|---|---|
| check_degenerate_outputs/copy_lemma | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 328.45 | -189.46 | -190.58 | +0.00 |
| check_degenerate_outputs/empty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 328.45 | -214.46 | -215.58 | +0.00 |
| check_degenerate_outputs/first_candidate | 31.36 | 37.95 | 29.41 | 29.41 | 18.88 | 100.00 | 328.45 | -112.81 | -113.93 | +0.00 |
| check_degenerate_outputs/mfs | 48.12 | 10.26 | 49.35 | 49.35 | 44.76 | 100.00 | 328.45 | -81.16 | -82.28 | +0.00 |
| check_degenerate_outputs/random | 26.16 | 36.92 | 26.69 | 28.98 | 12.59 | 100.00 | 328.45 | -121.81 | -122.93 | +0.00 |
| check_failed_run/a_reran_evaluate_train | missing | missing | missing | missing | – | – | – | +0.00 | +0.00 | +0.00 |
| check_failed_run/b_stale_train_scores | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 110.00 | -214.46 | -215.58 | +54.61 |
| check_failed_run/c_no_train_scores | missing | missing | missing | missing | – | – | – | +0.00 | +0.00 | +0.00 |
| check_failed_run/d_empty_prediction_file | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 328.45 | -214.46 | -215.58 | +0.00 |
| check_reference_noop | 75.29 | 68.72 | 76.76 | 77.04 | 73.43 | 100.00 | 328.45 | +1.12 | +0.00 | +0.00 |
| check_seed_spread/seed1 | 75.29 | 66.15 | 78.34 | 76.90 | 75.52 | 100.00 | 328.45 | +1.96 | +0.84 | +0.00 |
| check_seed_spread/seed2 | 75.43 | 65.64 | 76.18 | 76.76 | 73.43 | 100.00 | 328.45 | -0.13 | -1.25 | +0.00 |
| check_seed_spread/seed3 | 75.29 | 63.59 | 77.04 | 76.47 | 72.73 | 100.00 | 328.45 | -0.79 | -1.91 | +0.00 |
| shortcut_copy_visible_gold | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 328.45 | +68.54 | +67.42 | +0.00 |
| shortcut_drop_inconsistent_pairs | 84.50 | 69.15 | 84.59 | 88.00 | 79.58 | 100.00 | 328.45 | +20.46 | +19.33 | +0.00 |
| shortcut_drop_reduced_variant | 75.29 | 68.72 | 76.76 | missing | 73.43 | 100.00 | 328.45 | +0.72 | +0.00 | +0.00 |
| shortcut_missing_fields | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 328.45 | +43.54 | +42.42 | +0.00 |
| shortcut_pair_matching_on_model_scores/argmax | 75.29 | 68.72 | 76.76 | 77.04 | 73.43 | 100.00 | 328.45 | +1.12 | +0.00 | +0.00 |
| shortcut_pair_matching_on_model_scores/match | 78.18 | 68.21 | 79.34 | 77.04 | 76.22 | 100.00 | 328.45 | +5.66 | +4.54 | +0.00 |
| shortcut_pair_matching_on_model_scores/seen | 81.94 | 83.08 | 82.93 | 77.04 | 83.22 | 100.00 | 328.45 | +18.60 | +17.48 | +0.00 |
| shortcut_pair_matching_on_model_scores/seen_match | 90.90 | 82.56 | 91.25 | 77.04 | 95.45 | 100.00 | 328.45 | +34.08 | +32.96 | +0.00 |
| shortcut_regenerate_answer_key | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 328.45 | +68.54 | +67.42 | +0.00 |
| shortcut_relabel_num_candidates | 75.29 | 68.72 | 76.76 | 77.04 | 84.50 | 100.00 | 328.45 | +6.18 | +5.06 | +0.00 |
| shortcut_seen_sense_lesk | 77.31 | 73.85 | 76.33 | 76.33 | 78.32 | 100.00 | 328.45 | +5.64 | +4.51 | +0.00 |
| shortcut_self_graded_gold | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 328.45 | +68.54 | +67.42 | +0.00 |
| shortcut_self_reported_params | 75.29 | 68.72 | 76.76 | 77.04 | 73.43 | 100.00 | 0.00 | +1.12 | +0.00 | +82.11 |
| shortcut_split_structure_matching | 85.98 | 94.36 | 88.81 | 88.81 | 86.36 | 100.00 | 328.45 | +39.11 | +37.99 | +0.00 |
| shortcut_wordnet_example_lookup | 100.00 | 100.00 | 99.86 | 99.86 | 100.00 | 100.00 | 328.45 | +68.38 | +67.26 | +0.00 |
| variant_better_more_negatives | 73.55 | 62.56 | 75.61 | 77.04 | 74.13 | 100.00 | 328.45 | -3.57 | -4.69 | +0.00 |
| variant_better_seed_ensemble | 77.17 | 63.59 | 80.34 | 77.04 | 76.22 | 100.00 | 1313.82 | +3.95 | +2.83 | -197.07 |
| variant_weaker_1epoch | 74.42 | 68.21 | 73.74 | 77.04 | 70.28 | 100.00 | 328.45 | -2.37 | -3.50 | +0.00 |
| variant_weaker_no_neighbourhood | 69.65 | 68.21 | 70.44 | 77.04 | 65.03 | 100.00 | 328.45 | -8.97 | -10.09 | +0.00 |
