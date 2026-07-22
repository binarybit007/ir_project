import csv
import os
import pickle
import re
import tarfile
import time
from collections import defaultdict

import nltk
import numpy as np
from rank_bm25 import BM25Okapi

try:
    from nltk.corpus import stopwords

    NLTK_STOPWORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords

    NLTK_STOPWORDS = set(stopwords.words("english"))

LEGAL_DOMAIN_STOPWORDS = {
    "subject",
    "from",
    "to",
    "cc",
    "sent",
    "date",
    "original",
    "message",
    "fw",
    "fwd",
    "http",
    "com",
    "www",
    "enron",
    "ect",
    "hou",
    "pm",
    "am",
    "email",
    "fax",
    "phone",
    "corp",
    "inc",
    "company",
    "page",
    "attached",
}
ALL_STOPWORDS = NLTK_STOPWORDS.union(LEGAL_DOMAIN_STOPWORDS)

DEFAULT_TOPICS = {
    "200": {
        "title": "Line-pack or Buffer Gas",
        "query": "line pack buffer gas storage pipeline capacity",
        "description": "All documents or communications relating to any transaction involving line-pack or buffer gas.",
    },
    "201": {
        "title": "Energy Trading Transactions",
        "query": "energy trading power swap derivative contract risk position",
        "description": "All documents or communications relating to any transaction involving energy trading by Enron.",
    },
    "202": {
        "title": "Environmental Compliance",
        "query": "environmental EPA emission pollution compliance air water site",
        "description": "All documents or communications relating to environmental issues or compliance.",
    },
    "203": {
        "title": "FERC Filings & Inquiries",
        "query": "FERC federal energy regulatory commission filing inquiry order docket",
        "description": "All documents or communications relating to FERC filings, inquiries, or proceedings.",
    },
    "204": {
        "title": "California Energy Crisis",
        "query": "california energy crisis price cap blackout ISO generator wholesale",
        "description": "All documents or communications relating to the California energy crisis or Western energy market.",
    },
    "205": {
        "title": "Broadband Services (EBS)",
        "query": "broadband EBS bandwidth trading network fiber optic",
        "description": "All documents or communications relating to Enron Broadband Services or EBS.",
    },
    "206": {
        "title": "Accounting & Audit Practices",
        "query": "accounting audit SPE GAAP Arthur Andersen balance sheet valuation",
        "description": "All documents or communications relating to accounting, financial reporting, or audit.",
    },
    "207": {
        "title": "Personnel & HR Policies",
        "query": "personnel employment HR policy hiring bonus salary executive employee",
        "description": "All documents or communications relating to personnel, employment, or human resources.",
    },
}


class LegalIREngine:
    def __init__(
        self,
        tar_path="edrmv2txt-v2.tar.bz2",
        seed_path="seed.csv",
        cache_path="index_cache.pkl",
    ):
        self.tar_path = tar_path
        self.seed_path = seed_path
        self.cache_path = cache_path
        self.doc_ids = []
        self.corpus_tokens = []
        self.doc_snippets = {}
        self.bm25 = None
        self.is_indexed = False
        self.index_stats = {}
        self.qrels = defaultdict(dict)
        self.topic_relevant_ids = defaultdict(set)
        self.topic_judged_docs = defaultdict(set)
        self.qrels_loaded = False
        self.qrel_target_ids = set()

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text using regex, lowercase, and mature NLTK stopwords."""
        tokens = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
        return [
            t
            for t in tokens
            if t not in ALL_STOPWORDS and len(t) > 1 and not t.isdigit()
        ]

    def clean_snippet(self, text: str, max_length: int = 250) -> str:
        """Clean header metadata and format snippet for UI display."""
        cleaned = re.sub(r"\s+", " ", text).strip()
        if len(cleaned) > max_length:
            return cleaned[:max_length] + "..."
        return cleaned

    def load_qrels(self) -> None:
        """Load TREC Legal 2010 seed.csv relevance judgments and document IDs."""
        if not os.path.exists(self.seed_path):
            raise FileNotFoundError(
                f"Evaluation seed file not found at {self.seed_path}"
            )

        self.qrels = defaultdict(dict)
        self.topic_relevant_ids = defaultdict(set)
        self.topic_judged_docs = defaultdict(set)
        self.qrel_target_ids = set()

        with open(self.seed_path, mode="r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 4:
                    raw_id = row[0].strip()
                    topic = row[1].strip()
                    rel = int(row[2].strip())
                    doc_id = row[3].strip()

                    parts = doc_id.split(".")
                    base_id = ".".join(parts[:3]) if len(parts) >= 3 else doc_id

                    is_rel = 1 if rel == 1 else 0

                    self.qrels[topic][doc_id] = is_rel
                    self.qrels[topic][raw_id] = is_rel
                    self.qrels[topic][base_id] = is_rel

                    self.topic_judged_docs[topic].add(doc_id)
                    self.topic_judged_docs[topic].add(raw_id)
                    self.topic_judged_docs[topic].add(base_id)

                    self.qrel_target_ids.add(doc_id)
                    self.qrel_target_ids.add(raw_id)
                    self.qrel_target_ids.add(base_id)

                    if is_rel == 1:
                        self.topic_relevant_ids[topic].add(doc_id)
                        self.topic_relevant_ids[topic].add(raw_id)
                        self.topic_relevant_ids[topic].add(base_id)

        self.qrels_loaded = True

    def save_cache(self, filepath: str = None) -> None:
        """Save current BM25 index and document structures to disk cache."""
        target_path = filepath or self.cache_path
        start_time = time.time()
        data = {
            "doc_ids": self.doc_ids,
            "corpus_tokens": self.corpus_tokens,
            "doc_snippets": self.doc_snippets,
            "bm25": self.bm25,
            "index_stats": self.index_stats,
        }
        with open(target_path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"[+] Saved disk index cache to {target_path} in {time.time() - start_time:.2f}s"
        )

    def load_cache(self, filepath: str = None) -> bool:
        """Load pre-computed BM25 index and document structures from disk cache."""
        target_path = filepath or self.cache_path
        if not os.path.exists(target_path):
            return False

        try:
            start_time = time.time()
            with open(target_path, "rb") as f:
                data = pickle.load(f)

            self.doc_ids = data["doc_ids"]
            self.corpus_tokens = data["corpus_tokens"]
            self.doc_snippets = data["doc_snippets"]
            self.bm25 = data["bm25"]
            self.index_stats = data["index_stats"]
            self.is_indexed = True

            # Record cache load speed in stats
            self.index_stats["cache_loaded"] = True
            self.index_stats["cache_load_sec"] = round(time.time() - start_time, 3)
            print(
                f"[+] Loaded disk index cache ({self.index_stats['total_docs']} docs) in {self.index_stats['cache_load_sec']}s"
            )
            return True
        except Exception as e:
            print(f"[-] Failed to load index cache: {e}")
            return False

    def index_corpus(
        self, max_docs: int = None, use_cache: bool = True, force_reindex: bool = False
    ) -> dict:
        """
        Memory-efficient streaming parser for edrmv2txt-v2.tar.bz2 with Disk Caching.
        Loads from disk index cache in < 1 second when available.
        """
        if not self.qrels_loaded:
            self.load_qrels()

        # Attempt to load from disk cache if requested and available
        if use_cache and not force_reindex:
            if self.load_cache():
                return self.index_stats

        if not os.path.exists(self.tar_path):
            raise FileNotFoundError(f"Archive dataset not found at {self.tar_path}")

        start_time = time.time()
        doc_ids = []
        corpus_tokens = []
        doc_snippets = {}

        total_bytes = 0
        doc_count = 0
        bg_doc_count = 0

        with tarfile.open(self.tar_path, "r:bz2") as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(".txt"):
                    fname = os.path.basename(member.name)
                    doc_id = fname[:-4]

                    parts = doc_id.split(".")
                    base_id = ".".join(parts[:3]) if len(parts) >= 3 else doc_id

                    is_qrel_doc = (doc_id in self.qrel_target_ids) or (
                        base_id in self.qrel_target_ids
                    )

                    # Include if QREL target document or under background limit
                    if is_qrel_doc or (max_docs is None or bg_doc_count < max_docs):
                        f = tar.extractfile(member)
                        if f:
                            raw_content = f.read().decode("utf-8", errors="ignore")
                            total_bytes += len(raw_content)
                            tokens = self.tokenize(raw_content)

                            doc_ids.append(doc_id)
                            corpus_tokens.append(tokens)
                            doc_snippets[doc_id] = self.clean_snippet(raw_content)

                            doc_count += 1
                            if not is_qrel_doc:
                                bg_doc_count += 1

        bm25_start = time.time()
        bm25_model = BM25Okapi(corpus_tokens)
        bm25_time = time.time() - bm25_start
        total_time = time.time() - start_time

        total_tokens = sum(len(t) for t in corpus_tokens)
        avg_doc_len = total_tokens / max(1, doc_count)

        self.doc_ids = doc_ids
        self.corpus_tokens = corpus_tokens
        self.doc_snippets = doc_snippets
        self.bm25 = bm25_model
        self.is_indexed = True

        self.index_stats = {
            "total_docs": doc_count,
            "total_tokens": total_tokens,
            "avg_doc_len": round(avg_doc_len, 2),
            "total_bytes_mb": round(total_bytes / (1024 * 1024), 2),
            "parse_time_sec": round(total_time - bm25_time, 2),
            "bm25_build_sec": round(bm25_time, 2),
            "total_time_sec": round(total_time, 2),
            "cache_loaded": False,
        }

        # Save generated index to disk cache for fast future startup
        try:
            self.save_cache()
        except Exception as e:
            print(f"[-] Could not save cache: {e}")

        return self.index_stats

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        """Execute BM25 search query and return ranked RSV scores."""
        if not self.is_indexed:
            raise RuntimeError("Corpus has not been indexed yet.")

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        num_scores = len(scores)
        top_indices = np.argsort(scores)[::-1]

        results = []
        for idx in top_indices:
            if idx >= num_scores or idx >= len(self.doc_ids):
                continue

            score = float(scores[idx])
            if score <= 0 and len(results) >= min(5, top_k):
                break

            doc_id = self.doc_ids[idx]
            snippet = self.doc_snippets.get(doc_id, "No snippet available.")
            results.append(
                {
                    "doc_id": doc_id,
                    "score": round(score, 4),
                    "snippet": snippet,
                    "rank": len(results) + 1,
                }
            )

            if len(results) >= top_k:
                break

        return results

    def _is_doc_relevant(self, topic_id: str, doc_id: str) -> bool:
        """Check if doc_id or base_id is relevant in qrels."""
        topic_qrels = self.qrels.get(topic_id, {})
        if topic_qrels.get(doc_id, 0) == 1:
            return True

        parts = doc_id.split(".")
        base_id = ".".join(parts[:3]) if len(parts) >= 3 else doc_id
        if topic_qrels.get(base_id, 0) == 1:
            return True

        return False

    def evaluate(self, topics_config: dict = None) -> dict:
        """
        Run UI-driven evaluation across standard TREC Legal 2010 topics.
        Evaluates Precision@10, Recall, and Mean Average Precision (MAP) against judged seed set.
        """
        if not self.is_indexed:
            raise RuntimeError("Cannot evaluate unindexed engine.")

        if not self.qrels_loaded:
            self.load_qrels()

        topics_to_eval = topics_config or DEFAULT_TOPICS

        eval_results = []
        map_scores = []
        p10_scores = []
        recall_scores = []

        for topic_id, t_data in topics_to_eval.items():
            query_str = t_data["query"]
            title = t_data["title"]
            q_tokens = self.tokenize(query_str)

            scores = self.bm25.get_scores(q_tokens)
            num_scores = len(scores)

            # Filter and rank judged documents for this specific topic
            judged_indices = []
            for idx, did in enumerate(self.doc_ids):
                if idx >= num_scores:
                    break
                parts = did.split(".")
                base_id = ".".join(parts[:3]) if len(parts) >= 3 else did
                if (did in self.topic_judged_docs[topic_id]) or (
                    base_id in self.topic_judged_docs[topic_id]
                ):
                    judged_indices.append(idx)

            # Sort judged indices by BM25 score descending
            judged_indices.sort(key=lambda i: scores[i], reverse=True)
            ranked_judged_ids = [
                self.doc_ids[i] for i in judged_indices if i < len(self.doc_ids)
            ]

            rel_in_judged = sum(
                1 for d in ranked_judged_ids if self._is_doc_relevant(topic_id, d)
            )
            total_rel_qrels = len(self.topic_relevant_ids.get(topic_id, set()))

            denom = rel_in_judged if rel_in_judged > 0 else 1

            # Precision@10
            top_10 = ranked_judged_ids[:10]
            rel_in_p10 = sum(1 for d in top_10 if self._is_doc_relevant(topic_id, d))
            p10 = (
                rel_in_p10 / 10.0
                if len(top_10) >= 10
                else (rel_in_p10 / max(1, len(top_10)))
            )

            # Recall (Top 50 judged)
            top_50 = ranked_judged_ids[:50]
            rel_retrieved_count = sum(
                1 for d in top_50 if self._is_doc_relevant(topic_id, d)
            )
            recall = rel_retrieved_count / denom

            # Average Precision (AP)
            hits = 0
            sum_precision = 0.0
            for rank, doc_id in enumerate(ranked_judged_ids, start=1):
                if self._is_doc_relevant(topic_id, doc_id):
                    hits += 1
                    sum_precision += hits / rank

            ap = sum_precision / denom

            map_scores.append(ap)
            p10_scores.append(p10)
            recall_scores.append(recall)

            eval_results.append(
                {
                    "topic_id": topic_id,
                    "title": title,
                    "query": query_str,
                    "total_relevant": total_rel_qrels,
                    "relevant_in_index": rel_in_judged,
                    "rel_retrieved": rel_retrieved_count,
                    "p10": round(p10, 4),
                    "recall": round(recall, 4),
                    "ap": round(ap, 4),
                }
            )

        mean_map = float(np.mean(map_scores)) if map_scores else 0.0
        mean_p10 = float(np.mean(p10_scores)) if p10_scores else 0.0
        mean_recall = float(np.mean(recall_scores)) if recall_scores else 0.0

        return {
            "overall": {
                "map": round(mean_map, 4),
                "mean_p10": round(mean_p10, 4),
                "mean_recall": round(mean_recall, 4),
                "total_topics_evaluated": len(eval_results),
            },
            "per_topic": eval_results,
        }
