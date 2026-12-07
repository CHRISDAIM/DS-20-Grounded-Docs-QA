# Grounded Python technical-doc Q&A with citations
An extractive, citation-first alternative to unconstrained generation for developer support. Fixed [CPython 3.13.0 documentation revision](https://github.com/python/cpython/tree/v3.13.0/Doc/library), eight modules. Ingests and indexes reStructuredText directives, ranks passages, and returns one excerpt with a citation or refuses when a fixed similarity cutoff is not met. **Not a generative LLM RAG system** and does not guarantee answer relevance.

Compare Jaccard to word/character TF-IDF retrieval on a transparent, small, author-written question benchmark. Inspect MRR and recall@1/@3; out-of-scope refusal is a separate diagnostic. Questions are illustrative, not a representative external test. Treat citation presence and correctness as different: score citation entailment and calibrate refusal on independent requests before use. Monitor missing modules, wrong-version answers, low retrieval scores and unresolved user queries. Preserve the [Python documentation license](https://docs.python.org/3/license.html).

### Run locally (Python 3.12)

```sh
python -m pip install -r requirements.txt
python run.py train
python run.py predict
python run.py serve --port 8000
```

The report is `outputs/report.html`; its JSON includes source URLs, file sizes and SHA-256 hashes. Training downloads source data into an untracked cache. `GET /health` checks whether a local model artifact exists. `POST /predict` takes JSON `{"input":"your query"}`; for image projects use `"base64:"` followed by base64-encoded PNG/JPEG bytes, or pass a local image path to the CLI only. The local service is an educational demo, not an authenticated production endpoint.

After training, run `python smoke.py` for a local HTTP/CLI integration check. For vision projects training writes a local benchmark image to `example.png` only for the smoke test, excluded from version control.
