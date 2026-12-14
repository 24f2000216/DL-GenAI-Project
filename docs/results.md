# Results and analysis

## Reported model comparison

The project report compares three approaches on the Smart MCQ Solver challenge:

| Rank | Approach | Model | Reported MAP@3 |
|---:|---|---|---:|
| 1 | Graph neural network | **AeroGNN** | **0.75311** |
| 2 | Classical ML | **LightGBM + TF-IDF/Count** | **0.75228** |
| 3 | Retrieval + zero-shot | **RAG** | **0.74688** |

![Model comparison](../assets/model-comparison.png)

**Provenance:** these scores are transcribed from the “Model Comparison” section of [`report.pdf`](report.pdf). They are reported test-set scores, not locally recomputed values.

**Note on the ensemble:** the final notebook combines a similarity baseline, LightGBM probabilities, and AeroGNN top-3 rankings. Its test-set score is not recorded in the repository, so it is not included in the table.

## AeroGNN training behaviour

The final notebook's AeroGNN was trained for 50 epochs on a 75/25 split. The extracted log shows:

- Initial validation MAP@3: **0.4873** (epoch 0)
- Best validation MAP@3: **0.9890** (epoch 47)
- Final validation MAP@3: **0.9820** (epoch 49)
- Final training loss: **0.0948**

![AeroGNN training curve](figures/aerognn-training-curve.png)

The full epoch-level log is in [`results/gnn-training-history.csv`](../results/gnn-training-history.csv).

> The validation MAP@3 above is measured on a held-out 25% split of the training data. It is not directly comparable to the reported test-set score, which is computed on the competition test set.

## Why the ML baseline is competitive

The report identifies two dataset-level effects that favour classical feature engineering:

### 1. Majority-class bias

Options **B** and **C** are the most frequent correct labels. Because MAP@3 gives partial credit, a model that ranks B and C highly can score well even when its top-1 prediction is wrong.

![Answer distribution](figures/answer-distribution.png)

### 2. Option length is predictive

About **66%** of correct options are longer than the mean option length. The LightGBM pipeline explicitly receives option-length statistics, so it can exploit this signal directly.

![Option-length analysis](figures/option-length-boxplot.png)

This also explains why the ML approach can appear to “memorize” the training data: the signal is partly a property of how the options were constructed, not only of the question semantics.

## Interpretability of the three approaches

| Approach | Main signal | Strength | Weakness |
|---|---|---|---|
| LightGBM | Text statistics, n-grams, option length | Fast, interpretable, strong baseline | Relies on surface patterns; can overfit |
| AeroGNN | Word-transition graph and attention | Captures local relational structure | Expensive; sensitive to graph construction |
| RAG | Retrieved similar questions + zero-shot classifier | Uses training knowledge explicitly | Retrieved context can be redundant; costlier inference |

## Retrieval-specific observation

The RAG experiment found very high similarity scores between prompts, with some values reaching **1.0**. This suggests that the dataset is unusually clean or possibly synthetically generated. It also means that retrieval can return near-duplicate context, which limits the benefit of adding more retrieved chunks.

## Limitations

1. **No frozen evaluation harness.** The repository contains notebooks and reported scores, but not a single script that reproduces the reported result end to end.
2. **Reported test-set scores only.** The reported scores are not accompanied by a locked held-out evaluation.
3. **Class imbalance.** B and C dominate the label distribution, so aggregate MAP@3 can hide poor performance on under-represented labels.
4. **Surface heuristics.** Option length and stopword counts are strong predictors, which raises questions about how much true reasoning the models learn.
5. **Kaggle-specific code.** Hardcoded paths and `kaggle_secrets` make local reproduction harder.
6. **Ensemble score missing.** The final rank-fusion notebook does not record its own test-set result.

## Next steps

- Build a `src/` package with a shared preprocessing module, fixed seeds, and a CLI.
- Add a locked evaluation split and report per-label MAP@3, not only the aggregate.
- Run length-controlled and class-balanced ablations to measure how much performance comes from superficial cues.
- Compare the final rank fusion against each individual branch under the same evaluation protocol.
- Add calibration analysis for LightGBM and the transformer ensembles.
