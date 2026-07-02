"""
Retrieval layer.

Design choice: BM25 (rank_bm25), not embeddings.
- Zero heavy dependencies / no model download -> fast, reliable cold starts
  on a free hosting tier, which matters because the evaluator gives /health
  only 2 minutes to warm up and /chat only 30 seconds per call.
- The catalog is small (a few hundred items) and text is short and
  keyword-dense (assessment names, skill names, job levels) — exactly the
  regime where BM25 competes well with embeddings, and it's much easier to
  explain and debug in an interview than "the vector index returned this".
- If you want to extend this: swap `_tokenize`/`BM25Okapi` for a
  sentence-transformers + FAISS index behind the same `search()` interface.
  Nothing else in the app needs to change.
"""
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class CatalogIndex:
    def __init__(self, catalog_path: str):
        self.items: list[dict] = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        self._by_name_lower = {item["name"].lower(): item for item in self.items}

        corpus = [self._doc_text(item) for item in self.items]
        self._tokenized_corpus = [_tokenize(doc) for doc in corpus]
        self.bm25 = BM25Okapi(self._tokenized_corpus)

    @staticmethod
    def _doc_text(item: dict) -> str:
        parts = [
            item.get("name", ""),
            item.get("name", ""),  # weight the name a bit higher
            item.get("description", ""),
            " ".join(item.get("job_levels", [])),
            " ".join(item.get("test_type_labels", [])),
        ]
        return " ".join(p for p in parts if p)

    def search(self, query: str, top_k: int = 15, test_type_filter: set[str] | None = None) -> list[dict]:
        if not query.strip():
            return []
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(zip(self.items, scores), key=lambda x: x[1], reverse=True)

        results = []
        for item, score in ranked:
            if score <= 0:
                continue
            if test_type_filter and not (set(item.get("test_type", [])) & test_type_filter):
                continue
            results.append({**item, "_score": round(float(score), 3)})
            if len(results) >= top_k:
                break
        return results

    def find_by_name(self, name: str) -> dict | None:
        """Fuzzy-ish exact-ish lookup used for the 'compare' behavior and for
        name-level include/exclude in recommend, so we ground on the actual
        scraped record rather than the model's prior knowledge of e.g. what
        'OPQ' is.

        When a short/abbreviated name (like "Verify G+") matches several
        catalog variants (e.g. "Verify G+ - Ability Test Report", "Verify -
        G+", "SHL Verify Interactive G+"), picking the first dict-iteration
        hit is arbitrary and often wrong. Instead, among all substring
        matches, prefer the one BM25 ranks highest against the raw query —
        that tends to prefer the "primary" product over report/variant
        sub-pages, since the primary product's name has the most direct
        token overlap with a short reference to it.
        """
        name_lower = name.lower().strip()
        if name_lower in self._by_name_lower:
            return self._by_name_lower[name_lower]

        candidates = [
            item
            for item_name_lower, item in self._by_name_lower.items()
            if name_lower in item_name_lower or item_name_lower.split(" (")[0] in name_lower
        ]
        if candidates:
            if len(candidates) == 1:
                return candidates[0]
            candidate_urls = {c["url"] for c in candidates}
            ranked = self.search(name, top_k=len(self.items))
            for hit in ranked:
                if hit["url"] in candidate_urls:
                    return hit
            return candidates[0]  # fallback if none of them scored >0 in BM25

        # token overlap fallback for abbreviations like "GSA"
        hits = self.search(name, top_k=1)
        return hits[0] if hits else None
