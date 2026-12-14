# Introduction to Deep Learning and Generative AI Project

**Author:** Gursharan Singh · **Roll No:** 24f2000216

> This is a cleaned Markdown transcription of [`report.pdf`](report.pdf). The PDF is the authoritative version of the submitted report.

## Problem statement

We are expected to build a machine learning or AI-based model capable of solving complex multiple-choice questions. In the given dataset, each question (`prompt`) is accompanied by five options, exactly one of which is correct. The task is to build a model that, given the question and its options, predicts the correct option.

The problem focuses on evaluating a model's ability to understand context, reason across options, and rank answers effectively.

## Executive summary

Three approaches were used to tackle the problem statement.

### ML-based

We use basic features such as question length, option length, mean option length, stopword count, and unique-word count, together with TF-IDF and CountVectorizer. The model performs well on the test data with a score of **0.75228**, but it has a tendency to memorize the training data.

**Insights:**

- There is an imbalance in the data: options **B** and **C** are the majority classes and dominate the correct-answer label.
- If an option is longer than the other options, it is more likely to be the correct answer.

### GNN-based

We treat words as nodes and create a graph that represents each word as a node, connecting it with an edge to the word that comes immediately after it. Using this process, we create a word graph that contains this node format for all questions and options in the training dataset.

**Insights:**

- We observed around **2,541 unique words** in the vocabulary.
- The model learned well on the training dataset, giving a score of **0.75311**.

### RAG-based

We used pretrained models to tackle the problem statement. We used chunking, FAISS, tokenization, and a pretrained model, and obtained a score of **0.74688**.

## Evaluation

The problem statement uses **MAP@3** as the evaluation metric. The model gets three chances to predict the correct option; each wrong prediction reduces the score, but a correct answer in the top three still receives partial credit.

## Dataset

The dataset is structured around a multiple-choice question-answering task. It contains eight features:

- `id`: a simple index for each instance, starting from 1 and increasing sequentially.
- `prompt`: the question or query that needs to be answered.
- `A`, `B`, `C`, `D`, `E`: the five possible answer choices.
- `answer`: the correct label, indicating which option is the right answer for the given prompt.

Each row contains one index, one question, its five possible options, and the answer label.

## Preprocessing

To prepare the text for modeling:

- We used **spaCy** for tokenization and lemmatization.
- All words were converted to their lemma form (base word).
- Common prefixes and suffixes were removed.
- A vocabulary was built from the dataset, resulting in **2,541 unique tokens**.
- Each token was tracked with its frequency count.
- The dataset columns (`prompt` and options) were updated to store the lemmatized text instead of raw text.

This preprocessing step reduces noise, handles word variations, and ensures that the model works with a clean, consistent vocabulary.

## Tokenization strategy

Two tokenization strategies were used:

- **Sentence Transformer tokenization:** This uses subword tokenization. Instead of splitting text only by words, it breaks text into smaller units so that rare or unknown words can still be represented. This makes the embeddings more robust and keeps the vocabulary size manageable. It is the standard approach in modern transformer models.
- **spaCy tokenization:** Here we split the sentence and convert tokens to their base form using spaCy lemmatization.

## Modeling and experiments

### ML-based (LightGBM)

#### Data preparation

We begin by preprocessing the text using spaCy. Sentences are split into tokens, converted into their lemma (base) form, and cleaned. This ensures consistency across the dataset and reduces redundancy. The processed tokens are then ready for feature extraction.

#### Feature engineering

Three parallel transformations are applied:

- **Text statistics extractor:** Produces numerical features capturing text length, diversity, and style.
- **TF-IDF vectorizer:** Encodes the concatenated text into weighted term-frequency features, emphasizing distinctive words.
- **Count vectorizer:** Encodes raw word counts, capturing direct frequency information.

These are combined into a unified feature space using a `ColumnTransformer`.

#### Model training

The processed features are passed into a **LightGBM** classifier:

- Gradient boosting is used to build an ensemble of decision trees.
- Hyperparameters include 1,200 estimators, balanced class weights, and a moderate learning rate.
- This setup ensures robustness against class imbalance and captures both statistical and semantic signals from text.

### Why the ML-based model performs well

#### Majority classes (B, C)

Because the evaluation metric (MAP@3) allows the model three chances to predict the correct label, it often leans toward the majority classes. This increases the likelihood of scoring even if the first guess is wrong.

#### Longer options tend to be correct

Analysis shows that about **66%** of correct options are longer than the mean length of all options.

![Option-length analysis](figures/option-length-boxplot.png)

### GNN-based (AeroGNN)

#### Initialization

Each node is assigned an initial embedding vector. This serves as the base hidden representation for the graph. The initial embedding vectors are randomly initialized.

#### Hop contributions

The model aggregates information from neighboring nodes in multiple hops. At each hop, node embeddings are updated and scaled to capture both local and higher-order relationships.

#### Attention mechanism

An attention layer assigns weights to edges, allowing the model to focus more on important connections. This produces an adaptive adjacency matrix that guides information flow. It is also called **edge attention**.

#### Propagation

Node embeddings are propagated through the graph using the attention-weighted adjacency matrix. This ensures that each node representation incorporates context from its neighbors.

#### Hop-adaptive accumulation

Embeddings from different hops are combined adaptively, so the model balances information from immediate neighbors and distant nodes.

#### Final output

After all hops, the accumulated embedding is projected into the output space. This produces the final node representations used for downstream tasks such as classification or prediction.

### RAG-based

#### Data preparation

- **Chunking:** The raw dataset is split into smaller text chunks. This ensures that each chunk is semantically meaningful and manageable for embedding.
- **Formatting:** Each chunk is standardized (tokenized and lowercased) to prepare it for encoding.

#### Vector database construction

- **Encoder:** A sentence transformer model is used to convert each chunk into vector embeddings.
- **Indexing:** These embeddings are added into a FAISS index, which provides efficient similarity search over large collections.
- **Storage:** The FAISS index acts as the vector database, enabling fast retrieval of relevant chunks.

#### Retrieval

- **Query encoding:** A new query is encoded into a vector using the same sentence transformer.
- **FAISS lookup:** The query vector is compared against the FAISS index to retrieve the most similar chunks.
- **Candidate set:** The top-k chunks are selected for further processing.

#### Re-ranking

- **Cross-encoder:** A cross-encoder model evaluates the retrieved chunks jointly with the query.
- **Scoring:** Each candidate is assigned a relevance score based on semantic matching.
- **Ranking:** Candidates are re-ordered according to these scores, ensuring that the most relevant chunks are prioritized.

#### Classification

- **Zero-shot classifier:** The top re-ranked chunks are passed into a zero-shot classification model.
- **Label prediction:** The classifier assigns the most appropriate label from a predefined set, without requiring task-specific training.
- **Output:** The predicted label is returned as the final answer.

## Model comparison

We evaluated three different approaches on the same dataset. Their performance scores are summarized below:

| Model | Reported MAP@3 |
|---|---:|
| **AeroGNN** | **0.75311** |
| RAG | 0.74688 |
| ML-based model | 0.75228 |

![Model comparison](../assets/model-comparison.png)

## Observations

- **AeroGNN** achieved the highest score (**0.75311**), showing that graph-based representation with adaptive propagation captures relational information effectively.
- The **ML-based model** (**0.75228**) performed very close to AeroGNN, indicating that traditional feature engineering with TF-IDF and CountVectorizer remains competitive.
- **RAG** (**0.74688**) scored slightly lower but remained within range, suggesting that retrieval-augmented generation benefits from external knowledge but may be less optimized for this dataset.

## Conclusion

The results show that AeroGNN and the ML-based approach are nearly tied, with AeroGNN having a slight edge. This suggests that while advanced graph neural networks can leverage structural relationships, well-engineered classical ML pipelines can still deliver comparable performance. RAG trails slightly, highlighting the importance of dataset alignment with retrieval-based methods.

## References

- GNN — <https://arxiv.org/abs/2306.02376>
- PyTorch — <https://docs.pytorch.org/docs/2.13/index.html>
