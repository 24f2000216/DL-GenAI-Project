# Methodology

This document describes the final pipeline and the experimental branches that informed it. The notebooks remain the source of truth for executable code.

## 1. Problem formulation

Given a question `prompt` and five options `A–E`, predict a ranked list of three options. The evaluation metric is **MAP@3**:

- Rank 1 correct → contribution `1`
- Rank 2 correct → contribution `1/2`
- Rank 3 correct → contribution `1/3`
- Otherwise → contribution `0`

The score is averaged over all examples. MAP@3 rewards ranking the correct option highly, even when the top-1 prediction is wrong.

## 2. Shared preprocessing

The final notebook applies the following steps before modeling:

1. **Prompt cleaning** — remove common competition prefixes and suffixes such as “Determine the correct option:” and “carefully.”
2. **Lowercasing** — normalize casing for vocabulary and vectorizer features.
3. **spaCy lemmatization** — use `en_core_web_sm` to convert tokens to base forms.
4. **Vocabulary construction** — build a frequency-tracked vocabulary from the prompt and all five options.
5. **Text concatenation** — join the prompt and options for bag-of-words and TF-IDF features.

The reported preprocessing produced a vocabulary of approximately **2,541 lemmatized tokens**.

## 3. Branch A — LightGBM with text features

### Feature extraction

The final notebook uses a `ColumnTransformer` with three feature blocks:

| Block | Input | Output |
|---|---|---|
| Text statistics | `prompt`, `A`, `B`, `C`, `D`, `E` | Word count, sentence length, unique-word count, unique ratio, uppercase count, stopword count |
| TF-IDF | Concatenated prompt + options | Sparse n-gram features, `max_features=9000`, `ngram_range=(1, 3)` |
| CountVectorizer | Concatenated prompt + options | Sparse count features, `max_features=9000`, `ngram_range=(1, 3)` |

### Classifier

The final model is a LightGBM classifier with:

```text
n_estimators=1200
learning_rate=0.01
max_depth=12
min_child_samples=60
subsample=0.8
colsample_bytree=0.7
reg_alpha=0.1
reg_lambda=1.0
class_weight='balanced'
random_state=42
```

The earlier experiment in `2026-06-23_lightgbm-tfidf-count.ipynb` used a smaller configuration (`500` estimators, `max_features=5000`, no trigrams, `learning_rate=0.05`). The reported **0.75228** score is associated with the ML approach in the project report.

### Prediction

The classifier outputs five class probabilities. The top three labels form the prediction string, e.g. `B C A`.

## 4. Branch B — AeroGNN

AeroGNN treats words as graph nodes and word transitions as edges.

### Graph construction

- One node per unique lowercased token.
- A directed edge from each word to the next word in the same prompt or option.
- Word nodes are shared across the dataset, so the graph captures corpus-level transition structure.

### Architecture

The final notebook uses:

```text
embedding_dim = 168
hidden_dim    = 264
propagation   = 6
learning_rate = 0.001
epochs        = 50
```

The forward pass:

1. Project node embeddings into a hidden representation.
2. Compute an initial hop contribution.
3. For each propagation step:
   - Scale the previous representation.
   - Compute edge-attention scores from concatenated node features.
   - Symmetrically normalize the attention matrix.
   - Propagate hidden states with the normalized adjacency matrix.
   - Compute a hop-attention coefficient and accumulate the hop representation.
4. Project the final node representation into the output space.

### Scoring options

For each question-option pair:

- Collect the graph node IDs for the prompt and the option.
- Mean-pool their node embeddings.
- Score the option with the dot product between the prompt vector and option vector.
- Apply cross-entropy over the five option scores during training.
- At inference, take the top three options.

The final notebook's training log is preserved in [`results/gnn-training-history.csv`](../results/gnn-training-history.csv) and plotted in [`docs/figures/aerognn-training-curve.png`](figures/aerognn-training-curve.png).

## 5. Branch C — Retrieval-augmented generation

The RAG branch converts the training set into a retrieval corpus and uses a zero-shot classifier to rank options.

### Corpus construction

Each training row is formatted as:

```text
<prompt>  <text of the correct option> <correct label>
```

The text is split into chunks of **780 characters** with **40 characters of overlap** in the final notebook. The earlier RAG experiment used 1,000-character chunks with 100-character overlap and a richer formatted string containing every option.

### Retrieval

- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2`
- **Index:** `faiss.IndexFlatL2`
- **Initial retrieval:** top 10 chunks by L2 distance
- **Re-ranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each query–chunk pair
- **Final context:** top 4 re-ranked chunks

### Zero-shot classification

The retrieved chunks are inserted into a prompt:

```text
Context (similar questions):
<retrieved chunks>

Question
<prompt>

Options
A : ...
B : ...
C : ...
D : ...
E : ...
```

The classifier is `google/flan-t5-large`. The candidate labels are the raw option texts. The model's top three option texts are mapped back to labels `A–E`.

The earlier RAG experiment used `facebook/bart-large-mnli`; the final notebook uses FLAN-T5. The reported RAG score is **0.74688**.

## 6. Branch D — Similarity baseline

The final notebook also builds a nearest-neighbour baseline:

1. Encode all training prompts with `all-MiniLM-L6-v2`.
2. Encode the test prompt.
3. Compute cosine similarity against every training prompt.
4. If the best similarity is at least **0.95**, return the retrieved row's answer label.
5. Otherwise, return no prediction.

This is a high-precision, low-recall heuristic. Its main role in the final notebook is to anchor the rank fusion when a near-duplicate training question exists.

## 7. Final rank fusion

The final submission combines three signals:

```text
1. Similarity answer (if similarity >= 0.95)
2. LightGBM classes in descending probability order
3. AeroGNN top-3 classes
```

The fusion:

- Adds the similarity answer first when available.
- Appends LightGBM classes that are not already present.
- Appends AeroGNN classes that are not already present.
- Deduplicates and keeps the first three labels.

The RAG branch is implemented in the notebook but commented out of the final fusion. The ensemble's test-set score is not recorded in the repository.

## 8. Course milestones and additional experiments

The milestone notebooks explore additional transformer-based methods:

| Milestone | Method | Key details |
|---|---|---|
| M1 | Data and statistics | Answer-frequency analysis, prompt cleaning, text statistics |
| M2 | Hugging Face datasets | `datasets.load_dataset`, `.map()` feature construction |
| M3 | RAG | FAISS retrieval, cross-encoder re-ranking, zero-shot classification |
| M4 | LoRA multiple-choice | `bert-base-uncased`, `AutoModelForMultipleChoice`, LoRA with `r=8`, `alpha=16`, `query`/`value` targets |
| M5 | Model ensembling | `microsoft/deberta-v3-small` + `roberta-base`, softmax probabilities, weighted `0.7/0.3` ensemble, test-time augmentation, MAP@3 |

The BiLSTM experiment in `2026-07-24_bilstm.ipynb` scores each option independently:

- BERT tokenizer with `max_length=128`
- Embedding layer initialized from the tokenizer vocabulary
- Two-layer bidirectional LSTM
- Max-pooled prompt and option representations
- Concatenation of `[q, o, |q−o|, q⊙o]`
- MLP producing one score per option
- Cross-entropy over the five option scores

These experiments informed the final design but are not all part of the final submission.

## 9. Reproducibility notes

- The notebooks were executed on Kaggle with the competition dataset attached.
- Paths are hardcoded to `/kaggle/input/competitions/smart-mcq-solver-challenge/`.
- `kaggle_secrets` is used for optional Weights & Biases logging and is available only on Kaggle.
- The final notebook contains executed outputs, including EDA figures and the AeroGNN training curve.
- The reported scores come from the project report; the repository does not contain the test labels or a frozen evaluation harness.

## 10. Design observations

- **Text statistics are unexpectedly strong.** Option length and stopword counts carry substantial signal.
- **Class imbalance interacts with MAP@3.** Ranking B and C highly is a low-risk strategy under partial credit.
- **Graph propagation gives a small but real gain.** AeroGNN's reported score is the highest, but LightGBM is within `0.00083`.
- **Retrieval is limited by corpus redundancy.** High self-similarity can cause the retriever to return near-duplicate chunks, which reduces the value of additional context.
