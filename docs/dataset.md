# Dataset card — Smart MCQ Solver

## Overview

The project uses the **Smart MCQ Solver Challenge** dataset. Each example is a five-way multiple-choice question: one prompt and five candidate options, exactly one of which is correct.

The objective is to rank the correct option as highly as possible. Evaluation uses **MAP@3**, so a correct option in the top three receives partial credit.

## Schema

| Column | Type | Description |
|---|---|---|
| `id` | integer | Row identifier |
| `prompt` | string | Question stem |
| `A` | string | Option A |
| `B` | string | Option B |
| `C` | string | Option C |
| `D` | string | Option D |
| `E` | string | Option E |
| `answer` | string | Correct label (`A`–`E`) |

The training file therefore has **8 columns**. The test file contains the same columns except `answer`.

## Size and splits

| Split | Size | Notes |
|---|---:|---|
| Training | 2,000 rows | Observed from the final notebook's embedding output |
| Test | not recorded | Supplied by the Kaggle competition environment |

The final notebook uses a **75/25 train/validation split** for AeroGNN. The LightGBM experiment uses an **80/20 stratified split**, while the final notebook refits LightGBM on the full training set before generating test predictions.

## Label distribution

Options **B** and **C** are the most frequent correct labels. This imbalance is important because MAP@3 gives partial credit and can reward majority-class ranking strategies.

![Answer distribution](figures/answer-distribution.png)

Additional observations:

- About **66%** of correct options are longer than the mean option length.
- Prompt and option lengths vary substantially, which motivates the text-statistics features used by the LightGBM pipeline.
- The vocabulary built with spaCy contains approximately **2,541 unique lemmatized tokens**.

## Source and access

The notebooks expect the dataset to be attached to a Kaggle notebook at:

```text
/kaggle/input/competitions/smart-mcq-solver-challenge/
├── train.csv
├── test.csv
└── sample_submission.csv
```

To reproduce the experiments:

1. Open the project on Kaggle (or create a Kaggle notebook).
2. Attach the `smart-mcq-solver-challenge` competition dataset.
3. Open the desired notebook from [`notebooks/`](../notebooks/).
4. Run the cells in order.

The dataset is **not redistributed** in this repository. It remains subject to the competition's terms of use.

## Preprocessing

The shared preprocessing steps are:

- Lowercasing text.
- Removing common prompt prefixes and suffixes.
- Tokenization and lemmatization with spaCy (`en_core_web_sm`).
- Building a frequency-tracked vocabulary.
- Concatenating the prompt and all five options for text-vectorizer features.

The LightGBM pipeline additionally extracts per-column statistics:

- Word count
- Sentence length
- Unique-word count
- Unique-word ratio
- Uppercase-word count
- Stopword count

## Loading example

On Kaggle, the data can be loaded directly:

```python
import pandas as pd

TRAIN_DATA = "/kaggle/input/competitions/smart-mcq-solver-challenge/train.csv"
TEST_DATA = "/kaggle/input/competitions/smart-mcq-solver-challenge/test.csv"

train_df = pd.read_csv(TRAIN_DATA)
test_df = pd.read_csv(TEST_DATA)

print(train_df.shape)   # (2000, 8)
print(train_df.columns.tolist())
```

For a local run, replace the paths with the location of your downloaded CSV files.

## Intended use and limitations

This dataset is intended for research and coursework on multiple-choice question answering. It should not be used as a benchmark for real-world factual reliability without additional validation, because:

- The label distribution is imbalanced toward B and C.
- Option length is a strong superficial signal.
- The test labels are not publicly available in this repository.
- High retrieval similarity suggests that the dataset may be very clean or synthetically generated.
