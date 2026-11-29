# Notebook Validation Summary

All ten notebooks were executed sequentially from `01_data_exploration.ipynb` through `10_model_evaluation.ipynb` in the project virtual environment on 29 November 2026.

- Every non-empty code cell executed without an error, and fresh execution outputs are saved in the notebooks.
- Task 3 generated 2,550 rows with 27 columns, retained all 86 missing-transcript talks, and added a metadata-weighted `recommendation_text` while keeping the original unweighted `combined_text`.
- Task 7 generated 810 reproducible simulated interactions for 18 users across 100 talks; these are teaching data, not real user preferences.
- The refreshed Task 5 examples put more topical matches higher: for “Do schools kill creativity?” the five results are all education-related; for “Simplicity sells,” “Designing for simplicity” moved from rank 4 to rank 2.
- Task 10's TED-curated `related_talks` benchmark improved to `Precision@5 = 0.458`, `Recall@5 = 0.3867`, `Precision@10 = 0.3025`, and `Recall@10 = 0.5092`.
- The fixed held-out interaction sweep selected `0.8` content / `0.2` collaborative weighting (`F1@5 = 0.5187`, `n_neighbors=5`).

Run the notebooks in order (01 through 10) when recreating the processed data, recommendations, or evaluation outputs.
