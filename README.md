# Advanced Legal Document Search System with Probabilistic BM25 Ranking

An end-to-end Information Retrieval (IR) system designed for legal electronic discovery (e-discovery) using the **TREC Legal 2010 Learning Task** dataset (`edrmv2txt-v2.tar.bz2` corpus and `seed.csv` ground-truth relevance judgments).

---

## 🛠️ Tech Stack & Architecture

* **Environment & Package Manager:** `uv`
* **Backend Web Framework:** Flask (Python 3.13+)
* **IR Probabilistic Engine:** `rank-bm25` (BM25Okapi)
* **Data Processing & Analytics:** NumPy, Pandas, standard library `tarfile` streaming parser
* **Frontend UI:** Jinja2 templates + Bootstrap 5 (CDN) + FontAwesome 6 + MathJax

---

## 🚀 Setup & Execution Instructions

### 1. Initialize Project with `uv`

```bash
# Initialize uv project in current directory
uv init

# Install required dependencies
uv add flask rank-bm25 numpy pandas
```

### 2. Run Backend Web Server

```bash
# Launch Flask server with uv
uv run python app.py
```

The application will start on `http://127.0.0.1:5000`.

---

## 📐 Information Retrieval Methodology

### 1. BM25 Probabilistic Ranking Model
The system uses the **BM25 (Best Matching 20)** model, a non-linear term-weighting model derived from the Probabilistic Relevance Framework.

The Retrieval Status Value (RSV) score of document \(D\) for query \(Q = \{q_1, q_2, \dots, q_n\}\) is computed as:

$$\text{RSV}_{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

* **\(f(q_i, D)\):** Term frequency of term \(q_i\) in document \(D\).
* **\(|D|\) and \(\text{avgdl}\):** Length of document \(D\) and average document length in tokens.
* **\(k_1 = 1.5\):** Term frequency saturation parameter.
* **\(b = 0.75\):** Document length normalization parameter.
* **\(\text{IDF}(q_i)\):** Robertson-Spärck Jones Inverse Document Frequency:
  $$\text{IDF}(q_i) = \ln\left(\frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1\right)$$

### 2. Memory-Efficient Streaming Indexer
- The `edrmv2txt-v2.tar.bz2` archive is read sequentially via Python's `tarfile` module stream.
- Text content is extracted on the fly, tokenized, filtered against stopwords, and indexed into memory without loading the uncompressed multi-gigabyte tarball into RAM at once.

### 3. UI-Driven Evaluation Metrics
The evaluation module evaluates top retrieval results against `seed.csv` ground truth:
- **Precision@10 (P@10):** Proportion of relevant documents in top 10 results.
- **Recall:** Proportion of all known relevant documents retrieved for topic \(T\).
- **Mean Average Precision (MAP):** The mean of Average Precision (AP) across all TREC Legal 2010 topics (Topics 200–207).
