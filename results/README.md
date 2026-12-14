# Results

This folder contains result artifacts extracted from the project report and the final notebook.

## Files

| File | Description |
|---|---|
| [`model-comparison.csv`](model-comparison.csv) | Reported MAP@3 scores for the three main approaches |
| [`gnn-training-history.csv`](gnn-training-history.csv) | AeroGNN epoch-level training log extracted from the final notebook |

## Provenance

- **`model-comparison.csv`** is transcribed from the “Model Comparison” section of [`../docs/report.pdf`](../docs/report.pdf). The scores are reported test-set results, not locally recomputed values.
- **`gnn-training-history.csv`** was parsed from the printed output of the AeroGNN training cell in [`../notebooks/final/24f2000216_DG_T12026.ipynb`](../notebooks/final/24f2000216_DG_T12026.ipynb). It contains 50 epochs with training loss, validation MAP@3, training MAP@3, learning rate, and stop count.

## Summary

| Model | Reported MAP@3 |
|---|---:|
| AeroGNN | 0.75311 |
| LightGBM + TF-IDF/Count | 0.75228 |
| RAG | 0.74688 |

The final notebook's rank-fusion ensemble does not have a recorded test-set score in the repository.

## AeroGNN training snapshot

| Metric | Value |
|---|---:|
| Initial validation MAP@3 (epoch 0) | 0.4873 |
| Best validation MAP@3 (epoch 47) | 0.9890 |
| Final validation MAP@3 (epoch 49) | 0.9820 |
| Final training loss (epoch 49) | 0.0948 |

The validation score is computed on a 25% holdout of the training data and is not directly comparable to the reported test-set score.

See [`../docs/results.md`](../docs/results.md) for analysis and limitations.
