# Experiment log

This is the chronological record of the project. It preserves the reasoning behind each branch and links every experiment to its notebook.

## Timeline

| Date | Experiment | Notebook | Recorded outcome |
|---|---|---|---|
| 2026-06-19 | Simple mean-pooled neural baseline | [`2026-06-19_baseline-neural-network.ipynb`](../notebooks/experiments/2026-06-19_baseline-neural-network.ipynb) | End-to-end pipeline; no test-set score recorded |
| 2026-06-23 | LightGBM with TF-IDF and CountVectorizer | [`2026-06-23_lightgbm-tfidf-count.ipynb`](../notebooks/experiments/2026-06-23_lightgbm-tfidf-count.ipynb) | Report: **0.75228** MAP@3 |
| 2026-06-26 | RAG and ML insight notes | [`notes/2026-06-26-rag-and-ml-insights.md`](notes/2026-06-26-rag-and-ml-insights.md) | Hypothesis generation |
| 2026-07-03 | RAG with FAISS, cross-encoder, zero-shot | [`2026-07-03_rag-faiss-crossencoder.ipynb`](../notebooks/experiments/2026-07-03_rag-faiss-crossencoder.ipynb) | Report: **0.74688** MAP@3 |
| 2026-07-07 | AeroGNN | [`2026-07-07_aerognn.ipynb`](../notebooks/experiments/2026-07-07_aerognn.ipynb) | Early ~0.61; final report: **0.75311** MAP@3 |
| 2026-07-10 | Milestone 3 — RAG | [`m3-retrieval-augmented-generation.ipynb`](../notebooks/milestones/m3-retrieval-augmented-generation.ipynb) | Retrieval, re-ranking, zero-shot exercises |
| 2026-07-16 | Milestone 4 — LoRA multiple-choice | [`m4-lora-multiple-choice.ipynb`](../notebooks/milestones/m4-lora-multiple-choice.ipynb) | BERT multiple-choice + LoRA |
| 2026-07-20 | Milestone 5 — ensembling and MAP@3 | [`m5-ensembling-and-map3.ipynb`](../notebooks/milestones/m5-ensembling-and-map3.ipynb) | DeBERTa + RoBERTa weighted ensemble |
| 2026-07-24 | BiLSTM option scorer | [`2026-07-24_bilstm.ipynb`](../notebooks/experiments/2026-07-24_bilstm.ipynb) | Explored a transformer-token + BiLSTM architecture |
| 2026-08-03 | Final notebook | [`24f2000216_DG_T12026.ipynb`](../notebooks/final/24f2000216_DG_T12026.ipynb) | Rank fusion of similarity, LightGBM, and AeroGNN |

## 2026-06-19 — Simple neural baseline

**Goal:** Establish a complete training and submission pipeline.

**Method:**

- Lowercased whitespace tokenization.
- Vocabulary with `<PAD>` and `<UNK>`.
- Prompt padded to 200 tokens; each option padded to 100 tokens.
- Mean-pooled embedding layer followed by a two-layer MLP.
- Cross-entropy over five classes.
- Top-3 predictions for submission.

**Takeaway:** The pipeline worked, but mean pooling over a concatenated prompt/options sequence loses the option structure and does not model interactions between the question and each candidate.

## 2026-06-23 — LightGBM with text features

**Goal:** Test whether a strong classical baseline could compete with neural approaches.

**Method:**

- 80/20 stratified train/validation split.
- Text-statistics features for `prompt` and `A–E`.
- TF-IDF and CountVectorizer over concatenated text.
- LightGBM classifier with balanced class weights.
- Top-3 class probabilities for submission.

**Takeaway:** The model reached **0.75228** MAP@3 in the report, nearly matching the best neural approach. Feature engineering around option length and class frequency was highly effective.

## 2026-06-26 — RAG and ML insight notes

This was a thinking checkpoint rather than a scored experiment. The raw notes are preserved in [`notes/2026-06-26-rag-and-ml-insights.md`](notes/2026-06-26-rag-and-ml-insights.md).

**Questions explored:**

- Why does the ML model score higher than the ANN?
- How does MAP@3 change the incentive to predict majority classes?
- Can a retrieval corpus of question–answer pairs improve prediction?
- Would a statistical model such as LightGBM with TF-IDF complement RAG?

**Takeaway:** The notes identified the two effects that explain much of the project's performance: majority-class ranking and option-length bias.

## 2026-07-03 — RAG with FAISS, cross-encoder, and zero-shot classification

**Goal:** Use the training set as an external knowledge base.

**Method:**

- Format each training row as a combined question/options/correct-answer string.
- Chunk the strings into 1,000-character windows with 100-character overlap.
- Embed chunks with `all-MiniLM-L6-v2`.
- Index embeddings with `faiss.IndexFlatL2`.
- Retrieve candidates, re-rank with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Classify options with `facebook/bart-large-mnli` zero-shot classification.
- Map the top three option texts back to labels.

**Reported result:** **0.74688** MAP@3.

**Takeaway:** The retriever found highly similar questions, sometimes with similarity `1.0`. The high similarity suggests a very clean or synthetic dataset, and it also means retrieved context can be redundant. The RAG pipeline was slightly behind the classical and graph approaches.

## 2026-07-07 — AeroGNN

**Goal:** Model word-transition structure explicitly.

**Method:**

- Build a word graph from the training corpus: one node per token, directed edge to the next token.
- Initialize node embeddings.
- Apply edge attention, symmetric normalization, hop propagation, and hop-adaptive accumulation.
- Score each option by the dot product between mean-pooled prompt and option node embeddings.
- Train with cross-entropy over the five option scores.

**Progression:**

- Early experiment: approximately **0.61** MAP@3 with `propagation=2`.
- Final configuration: `embedding_dim=168`, `hidden_dim=264`, `propagation=6`, 50 epochs.
- Report: **0.75311** MAP@3.

**Takeaway:** The graph approach achieved the best reported score, but the margin over LightGBM was only **0.00083**. The result suggests that relational structure helps, but the dataset's surface signals remain dominant.

## 2026-07-10 → 2026-07-20 — Course milestones

### Milestone 3 — RAG

Exercises covered:

- Zero-shot classification with `facebook/bart-large-mnli`.
- FAISS retrieval with `all-MiniLM-L6-v2`.
- Cross-encoder re-ranking with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- RAG prompt construction and failure analysis.

### Milestone 4 — LoRA multiple-choice

Exercises covered:

- Mapping labels `A–E` to `0–4`.
- Formatting prompt/option pairs for `AutoModelForMultipleChoice`.
- Tokenization with `bert-base-uncased` at `max_length=128`.
- LoRA adapters with `r=8`, `lora_alpha=16`, `target_modules=["query", "value"]`, `lora_dropout=0.1`.
- Fine-tuning with Hugging Face `Trainer` and `DataCollatorForMultipleChoice`.
- Softmax inference on the fine-tuned model.

### Milestone 5 — Ensembling and MAP@3

Exercises covered:

- `microsoft/deberta-v3-small` and `roberta-base` option scoring.
- Simple probability averaging.
- Weighted ensemble: `0.7 × DeBERTa + 0.3 × RoBERTa`.
- Top-3 ranking and MAP@3 computation.
- Test-time augmentation with an instruction-augmented prompt.
- Comparison of top-1, confidence, and top-3 changes between DeBERTa and the ensemble.

## 2026-07-24 — BiLSTM option scorer

**Goal:** Combine transformer tokenization with a lightweight sequence model.

**Method:**

- BERT tokenizer with `max_length=128`.
- Embedding layer initialized with the tokenizer vocabulary.
- Two-layer bidirectional LSTM.
- Max-pooled question and option representations.
- Concatenation of `[question, option, |question − option|, question ⊙ option]`.
- MLP producing one score per option.
- Cross-entropy over five option scores.
- Top-3 predictions for submission.

**Takeaway:** The architecture models question–option interactions more directly than the baseline ANN. It was an exploratory branch and does not have a recorded test-set score in the repository.

## 2026-08-03 — Final notebook

**Goal:** Combine complementary signals into a single submission.

**Method:**

- EDA and rule baseline for option length.
- LightGBM pipeline trained on the full training set.
- AeroGNN trained for 50 epochs with a 75/25 split.
- Similarity baseline using cosine similarity and a `0.95` threshold.
- RAG branch implemented but commented out of the final fusion.
- Rank fusion: similarity → LightGBM → AeroGNN, deduplicated, top three.

**Takeaway:** The final notebook is an integration experiment. It preserves the full pipeline and its outputs, but its test-set score is not recorded in the repository.

## Historical path mapping

The repository was reorganized for readability. Original locations are preserved in Git history.

| Original path | Current path |
|---|---|
| `FinalNotebook/24f2000216_DG_T12026.ipynb` | `notebooks/final/24f2000216_DG_T12026.ipynb` |
| `notebooks/milestone-1.ipynb` | `notebooks/milestones/m1-data-and-statistics.ipynb` |
| `notebooks/milestone-2.ipynb` | `notebooks/milestones/m2-huggingface-datasets.ipynb` |
| `notebooks/milestone-3.ipynb` | `notebooks/milestones/m3-retrieval-augmented-generation.ipynb` |
| `notebooks/milestone-4.ipynb` | `notebooks/milestones/m4-lora-multiple-choice.ipynb` |
| `notebooks/milestone-5.ipynb` | `notebooks/milestones/m5-ensembling-and-map3.ipynb` |
| `track/19-jun/notebook.ipynb` | `notebooks/experiments/2026-06-19_baseline-neural-network.ipynb` |
| `track/23-jun/notebook.ipynb` | `notebooks/experiments/2026-06-23_lightgbm-tfidf-count.ipynb` |
| `track/3-jul/rag.ipynb` | `notebooks/experiments/2026-07-03_rag-faiss-crossencoder.ipynb` |
| `track/7-jul/gnn.ipynb` | `notebooks/experiments/2026-07-07_aerognn.ipynb` |
| `track/24-jul/bi-lstm.ipynb` | `notebooks/experiments/2026-07-24_bilstm.ipynb` |
| `track/26-jun/report.md` | `docs/notes/2026-06-26-rag-and-ml-insights.md` |
| `Report/24f2000216_DG_T12026.pdf` | `docs/report.pdf` |
