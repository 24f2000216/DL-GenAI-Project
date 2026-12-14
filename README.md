# Smart MCQ Solver

### Classical ML, Graph Neural Networks, and Retrieval-Augmented Generation for 5-way Multiple-Choice Answering

**Author:** Gursharan Singh · **Roll No:** 24f2000216<br>
**Course:** Introduction to Deep Learning and Generative AI<br>
**Task:** Predict the correct option (A–E) for complex multiple-choice questions<br>
**Metric:** MAP@3

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-FFD21E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-9ACD32)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

[Final notebook](notebooks/final/24f2000216_DG_T12026.ipynb) ·
[Project report](docs/report.pdf) ·
[Results](docs/results.md) ·
[Experiments](docs/experiments.md) ·
[Dataset card](docs/dataset.md)

---

## Abstract

This project studies five-way multiple-choice question answering on the **Smart MCQ Solver Challenge** dataset. The task is to rank the correct option among five candidates, evaluated with **MAP@3** so that a correct answer in the top three still receives partial credit.

Three complementary approaches were built and compared:

1. A **classical ML pipeline** using LightGBM with text-statistics features, TF-IDF, and CountVectorizer.
2. **AeroGNN**, a word-level graph neural network with edge attention and hop-adaptive propagation.
3. A **retrieval-augmented generation (RAG)** pipeline using SentenceTransformer embeddings, FAISS retrieval, cross-encoder re-ranking, and zero-shot classification.

The final notebook additionally combines a nearest-neighbour similarity baseline, LightGBM probabilities, and AeroGNN top-3 rankings through a rank-fusion step.

## Key contributions

- Reproduced and compared **three families of MCQ solvers**: classical ML, graph neural networks, and retrieval-augmented generation.
- Implemented **AeroGNN**, a word-transition graph with edge attention, symmetric normalization, and hop-adaptive propagation.
- Built an end-to-end **RAG pipeline** with FAISS retrieval, cross-encoder re-ranking, and zero-shot option classification.
- Identified two dataset-level effects that explain much of the performance: **B/C majority-class bias** and **option-length bias**.
- Packaged the work as a reproducible research-style repository with a report, experiment log, extracted figures, and result artifacts.

## Headline results

| Rank | Approach | Model | Reported MAP@3 |
|---:|---|---|---:|
| 1 | Graph neural network | **AeroGNN** | **0.75311** |
| 2 | Classical ML | **LightGBM + TF-IDF/Count** | **0.75228** |
| 3 | Retrieval + zero-shot | **RAG** | **0.74688** |

> Scores are the test-set results reported in [`docs/report.pdf`](docs/report.pdf). The final notebook's ensemble is a separate run and its test-set score is not recorded in the repository.

![Model comparison](assets/model-comparison.png)

## Approach

```mermaid
flowchart LR
    Q["Question + options A–E"] --> P["Preprocessing<br/>lowercase · strip prefixes/suffixes · spaCy lemmatisation"]

    P --> ML["Classical ML branch<br/>text statistics + TF-IDF + CountVectorizer"]
    P --> GNN["Graph branch<br/>word-transition graph + edge/hop attention"]
    P --> RAG["Retrieval branch<br/>MiniLM embeddings + FAISS + cross-encoder"]

    ML --> L["LightGBM<br/>5-way probabilities"]
    GNN --> A["AeroGNN<br/>top-3 ranked options"]
    RAG --> Z["FLAN-T5 zero-shot<br/>top-3 option labels<br/>(evaluated separately)"]

    L --> F["Rank fusion<br/>similarity → LightGBM → AeroGNN"]
    A --> F

    F --> S["submission.csv<br/>top-3 predictions"]
```

The final notebook uses **similarity → LightGBM → AeroGNN** rank fusion. The RAG branch is implemented and evaluated as a separate approach but is commented out of the final fusion.

## Key findings

- **B and C dominate the label distribution.** Because MAP@3 gives partial credit, a model can score well by ranking the majority classes highly even when it is uncertain.
- **Longer options are more likely to be correct.** About **66%** of correct options are longer than the mean option length, which makes option-length statistics a surprisingly strong signal.
- **Classical ML is highly competitive.** LightGBM with TF-IDF, CountVectorizer, and text statistics performs within **0.00083** of AeroGNN.
- **Retrieval similarity is unusually high.** Some prompt similarities reach **1.0**, suggesting a very clean or synthetically generated dataset.
- **Graph structure helps slightly.** AeroGNN captures word-transition relationships and achieves the best reported score, but the margin is small.

## Dataset

| Field | Description |
|---|---|
| `id` | Row identifier |
| `prompt` | The question stem |
| `A`, `B`, `C`, `D`, `E` | Five answer options |
| `answer` | Correct option label (`A`–`E`) |

- **Training rows:** 2,000 (observed in the final notebook's embedding output)
- **Options per question:** 5
- **Labels:** A, B, C, D, E
- **Data source:** `smart-mcq-solver-challenge` Kaggle competition environment
- **Committed data:** none — raw data is intentionally excluded

See [`docs/dataset.md`](docs/dataset.md) for the full data card and Kaggle setup instructions.

## Exploratory analysis

| Correct-answer distribution | Option-length distribution |
|---|---|
| ![Answer distribution](docs/figures/answer-distribution.png) | ![Option-length boxplot](docs/figures/option-length-boxplot.png) |

| Longer-option rule | AeroGNN training dynamics |
|---|---|
| ![Longer-option rule](docs/figures/longer-option-rule.png) | ![AeroGNN training curve](docs/figures/aerognn-training-curve.png) |

The AeroGNN run reaches a best validation MAP@3 of **0.9890** at epoch 47 (on a 25% holdout of the training data). Additional figures are in [`docs/figures/`](docs/figures/).

## Repository structure

```text
DL-GenAI-Project/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md                      # dataset card and download notes
├── docs/
│   ├── README.md                      # documentation index
│   ├── report.pdf                     # original 7-page project report
│   ├── report.md                      # clean Markdown version of the report
│   ├── dataset.md                     # schema, size, preprocessing, source
│   ├── methodology.md                 # model and pipeline details
│   ├── results.md                     # scores, insights, limitations
│   ├── experiments.md                 # chronological experiment log
│   ├── figures/                       # EDA and training figures
│   └── notes/                         # raw research notes (preserved)
├── notebooks/
│   ├── README.md                      # notebook guide and run order
│   ├── final/
│   │   └── 24f2000216_DG_T12026.ipynb
│   ├── milestones/
│   │   ├── m1-data-and-statistics.ipynb
│   │   ├── m2-huggingface-datasets.ipynb
│   │   ├── m3-retrieval-augmented-generation.ipynb
│   │   ├── m4-lora-multiple-choice.ipynb
│   │   └── m5-ensembling-and-map3.ipynb
│   └── experiments/
│       ├── 2026-06-19_baseline-neural-network.ipynb
│       ├── 2026-06-23_lightgbm-tfidf-count.ipynb
│       ├── 2026-07-03_rag-faiss-crossencoder.ipynb
│       ├── 2026-07-07_aerognn.ipynb
│       └── 2026-07-24_bilstm.ipynb
├── results/
│   ├── README.md
│   ├── model-comparison.csv
│   └── gnn-training-history.csv
└── assets/
    └── model-comparison.png
```

## Reproducing the work

The notebooks were developed and executed on Kaggle. They expect the competition dataset at:

```text
/kaggle/input/competitions/smart-mcq-solver-challenge/
├── train.csv
├── test.csv
└── sample_submission.csv
```

Local setup:

```bash
cd DL-GenAI-Project
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Then open [`notebooks/final/24f2000216_DG_T12026.ipynb`](notebooks/final/24f2000216_DG_T12026.ipynb) on Kaggle with the dataset attached. The `kaggle_secrets` import and `/kaggle/input/...` paths are Kaggle-specific; a local run requires replacing those paths and removing the secrets import.

## Experiment timeline

| Date | Experiment | Outcome |
|---|---|---|
| 2026-06-19 | Simple mean-pooled neural baseline | Established an end-to-end training and submission pipeline |
| 2026-06-23 | LightGBM + TF-IDF + CountVectorizer | Reported **0.75228** MAP@3 |
| 2026-06-26 | RAG and ML insight notes | Identified majority-class and option-length effects |
| 2026-07-03 | RAG with FAISS + cross-encoder + zero-shot | Reported **0.74688** MAP@3 |
| 2026-07-07 | AeroGNN | Early ~0.61; final reported **0.75311** MAP@3 |
| 2026-07-10 → 07-20 | Milestones 3–5: RAG, LoRA, ensemble/MAP@3 | Course milestone implementations |
| 2026-07-24 | BiLSTM option scorer | Explored a transformer-token + BiLSTM architecture |
| 2026-08-03 | Final notebook | Rank fusion of similarity, LightGBM, and AeroGNN |

See [`docs/experiments.md`](docs/experiments.md) for hypotheses, details, and notebook links.

## Documentation

- [Project report (PDF)](docs/report.pdf) · [Markdown transcription](docs/report.md)
- [Dataset card](docs/dataset.md)
- [Methodology](docs/methodology.md)
- [Results and analysis](docs/results.md)
- [Experiment log](docs/experiments.md)
- [Notebook guide](notebooks/README.md)

## Limitations and next steps

- The reported scores are test-set results; a locked held-out evaluation is not available in the repository.
- The final rank-fusion notebook does not record its own test-set score.
- The notebooks use hardcoded Kaggle paths and are not packaged as a reusable library.
- The strong majority-class and option-length signals suggest that the dataset may reward shallow heuristics; future work should test adversarial or length-balanced subsets.
- A natural next step is to extract the pipeline into a `src/` package with a CLI, fixed seeds, and a reproducible evaluation harness.

## Citation

If you use this work, please cite it using the metadata in [`CITATION.cff`](CITATION.cff):

```bibtex
@software{singh2026smartmcq,
  author  = {Singh, Gursharan},
  title   = {Smart MCQ Solver: Classical ML, AeroGNN, and RAG for Multiple-Choice Question Answering},
  year    = {2026},
  license = {MIT}
}
```

## Acknowledgements

This work was completed as part of the **Introduction to Deep Learning and Generative AI** course. The dataset was provided through the **Smart MCQ Solver Challenge** Kaggle competition. The implementation uses PyTorch, Hugging Face Transformers, SentenceTransformers, FAISS, scikit-learn, LightGBM, spaCy, and Weights & Biases.

## Responsible use

This project is a coursework and research exercise on a benchmark dataset. It is not intended for high-stakes decision-making, and its reported scores should not be interpreted as evidence of general factual reliability.

## License

This project is released under the [MIT License](LICENSE).
