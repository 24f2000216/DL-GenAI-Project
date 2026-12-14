# Notebook guide

The notebooks are preserved in the form in which they were executed on Kaggle. They are the executable source of truth for the project; the `docs/` folder explains the results.

## Recommended order

1. `milestones/m1-data-and-statistics.ipynb`
2. `milestones/m2-huggingface-datasets.ipynb`
3. `milestones/m3-retrieval-augmented-generation.ipynb`
4. `milestones/m4-lora-multiple-choice.ipynb`
5. `milestones/m5-ensembling-and-map3.ipynb`
6. `experiments/2026-06-19_baseline-neural-network.ipynb`
7. `experiments/2026-06-23_lightgbm-tfidf-count.ipynb`
8. `experiments/2026-07-03_rag-faiss-crossencoder.ipynb`
9. `experiments/2026-07-07_aerognn.ipynb`
10. `experiments/2026-07-24_bilstm.ipynb`
11. `final/24f2000216_DG_T12026.ipynb`

The final notebook is self-contained and is the best single entry point for understanding the complete solution.

## Final notebook

[`final/24f2000216_DG_T12026.ipynb`](final/24f2000216_DG_T12026.ipynb)

Contains:

- Imports, paths, and seed setup
- Prompt cleaning and spaCy lemmatization
- Exploratory data analysis
- Option-length rule baseline
- LightGBM pipeline
- AeroGNN implementation and training
- RAG/FAISS/cross-encoder pipeline
- Similarity baseline
- Rank fusion and submission generation

The notebook includes executed outputs, EDA figures, and the AeroGNN 50-epoch training log.

## Milestones

| Notebook | Focus |
|---|---|
| [`m1-data-and-statistics.ipynb`](milestones/m1-data-and-statistics.ipynb) | Answer distribution, prompt cleaning, text statistics |
| [`m2-huggingface-datasets.ipynb`](milestones/m2-huggingface-datasets.ipynb) | `datasets.load_dataset`, `.map()`, feature construction |
| [`m3-retrieval-augmented-generation.ipynb`](milestones/m3-retrieval-augmented-generation.ipynb) | FAISS retrieval, cross-encoder re-ranking, zero-shot classification |
| [`m4-lora-multiple-choice.ipynb`](milestones/m4-lora-multiple-choice.ipynb) | BERT multiple-choice + LoRA adapters |
| [`m5-ensembling-and-map3.ipynb`](milestones/m5-ensembling-and-map3.ipynb) | DeBERTa + RoBERTa ensemble, TTA, MAP@3 |

## Experiments

| Notebook | Approach | Recorded outcome |
|---|---|---|
| [`2026-06-19_baseline-neural-network.ipynb`](experiments/2026-06-19_baseline-neural-network.ipynb) | Mean-pooled embedding + MLP | Pipeline baseline; no score recorded |
| [`2026-06-23_lightgbm-tfidf-count.ipynb`](experiments/2026-06-23_lightgbm-tfidf-count.ipynb) | LightGBM + TF-IDF + CountVectorizer | Report: **0.75228** |
| [`2026-07-03_rag-faiss-crossencoder.ipynb`](experiments/2026-07-03_rag-faiss-crossencoder.ipynb) | RAG with FAISS + cross-encoder + zero-shot | Report: **0.74688** |
| [`2026-07-07_aerognn.ipynb`](experiments/2026-07-07_aerognn.ipynb) | Word-transition graph + attention | Early ~0.61; report: **0.75311** |
| [`2026-07-24_bilstm.ipynb`](experiments/2026-07-24_bilstm.ipynb) | BERT tokenizer + BiLSTM option scorer | Exploratory; no score recorded |

## Execution notes

- The notebooks use `/kaggle/input/competitions/smart-mcq-solver-challenge/` paths.
- `kaggle_secrets` is available only on Kaggle. The Weights & Biases logging is optional.
- Some notebooks install packages inline with `!pip install`; these cells are safe to skip if the environment already has the dependency.
- The milestone notebooks contain exercise prompts and solutions; they are not all full training pipelines.
- The final notebook is the only notebook with the complete rank-fusion submission.
