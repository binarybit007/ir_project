import time

from flask import Flask, flash, redirect, render_template, request, url_for

from ir_engine import DEFAULT_TOPICS, LegalIREngine

app = Flask(__name__)
app.secret_key = "probabilistic_legal_search_secret_key"

# Global IR Engine instance
engine = LegalIREngine(
    tar_path="edrmv2txt-v2.tar.bz2", seed_path="seed.csv", cache_path="index_cache.pkl"
)


@app.before_request
def ensure_indexed():
    """Ensure the corpus and QREL benchmark targets are loaded from disk cache on server startup."""
    if not engine.is_indexed:
        try:
            print("[*] Initializing Legal Search Engine...")
            # Load from index_cache.pkl if present, or index initial subset
            stats = engine.index_corpus(use_cache=True)
            if stats.get("cache_loaded"):
                print(
                    f"[+] Instant startup: Loaded {stats['total_docs']} indexed documents from disk cache in {stats['cache_load_sec']}s!"
                )
            else:
                print(
                    f"[+] Successfully indexed {stats['total_docs']} documents in {stats['total_time_sec']}s."
                )
        except Exception as e:
            print(f"[-] Indexing error on launch: {e}")


@app.route("/")
def index():
    """Home page with main search bar and corpus status."""
    return render_template(
        "index.html", stats=engine.index_stats, is_indexed=engine.is_indexed
    )


@app.route("/search", methods=["GET", "POST"])
def search():
    """Search endpoint displaying ranked BM25 RSV scores, snippets, and query execution timing."""
    query = request.args.get("q", "").strip() or request.form.get("q", "").strip()
    top_k = int(request.args.get("top_k", 20))

    if not query:
        return redirect(url_for("index"))

    start_time = time.time()
    results = engine.search(query=query, top_k=top_k)
    search_time_ms = round((time.time() - start_time) * 1000, 2)

    return render_template(
        "results.html",
        query=query,
        results=results,
        total_results=len(results),
        search_time_ms=search_time_ms,
        top_k=top_k,
        stats=engine.index_stats,
    )


@app.route("/evaluate", methods=["GET", "POST"])
def evaluate():
    """UI-driven evaluation system running queries against seed.csv qrels."""
    start_time = time.time()
    eval_data = engine.evaluate(topics_config=DEFAULT_TOPICS)
    eval_time_sec = round(time.time() - start_time, 2)

    return render_template(
        "evaluation.html",
        eval_data=eval_data,
        eval_time_sec=eval_time_sec,
        topics=DEFAULT_TOPICS,
        stats=engine.index_stats,
    )


@app.route("/index_corpus", methods=["POST"])
def trigger_index():
    """Route to re-index corpus with custom doc cap or full dataset."""
    try:
        doc_cap_str = request.form.get("max_docs", "").strip()
        max_docs = int(doc_cap_str) if doc_cap_str and doc_cap_str.isdigit() else None

        # Force a fresh re-index and update disk cache
        stats = engine.index_corpus(max_docs=max_docs, force_reindex=True)
        flash(
            f"Successfully re-indexed {stats['total_docs']} documents in {stats['total_time_sec']}s and updated disk cache!",
            "success",
        )
    except Exception as e:
        flash(f"Indexing failed: {str(e)}", "danger")

    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
