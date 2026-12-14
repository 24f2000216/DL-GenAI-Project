# Data

The raw competition data is **not committed** to this repository. It remains subject to the Smart MCQ Solver Challenge terms of use.

## Expected layout

On Kaggle, the notebooks expect:

```text
/kaggle/input/competitions/smart-mcq-solver-challenge/
├── train.csv
├── test.csv
└── sample_submission.csv
```

For a local run, download the files from the competition and place them in this folder:

```text
data/
├── train.csv
├── test.csv
└── sample_submission.csv
```

Then replace the `/kaggle/input/...` paths in the notebook with `data/...`.

## Files

| File | Description |
|---|---|
| `train.csv` | 2,000 labelled training questions with options `A–E` and an `answer` label |
| `test.csv` | Unlabelled test questions with the same feature columns |
| `sample_submission.csv` | Required submission format |

## Schema

| Column | Type | Description |
|---|---|---|
| `id` | integer | Row identifier |
| `prompt` | string | Question stem |
| `A`–`E` | string | Five answer options |
| `answer` | string | Correct label (`A`–`E`); training only |

## Notes

- The training set has **2,000 rows** (observed from the final notebook's embedding output).
- The test-set size is not recorded in this repository.
- Labels are imbalanced toward **B** and **C**.
- About **66%** of correct options are longer than the mean option length.
- The full data card is in [`../docs/dataset.md`](../docs/dataset.md).

## Download

Attach the `smart-mcq-solver-challenge` dataset in a Kaggle notebook, or download it from the competition page. If you add local CSV files, `.gitignore` will prevent them from being committed.
