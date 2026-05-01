"""TF-IDF support document retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import chunk_text
from validation_engine import filter_by_intent, rerank


@dataclass
class ChunkRecord:
    chunk: str
    source: str
    product: str


class SupportDocRetriever:
    """TF-IDF retriever over scraped corpus."""

    def __init__(self, corpus_by_product: Dict[str, List[str]]):
        self.corpus_by_product = corpus_by_product or {}
        self.chunk_records: List[ChunkRecord] = []
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), stop_words="english", max_features=5000
        )
        self.doc_matrix = None
        self._initialize()

    def _initialize(self) -> None:
        for product, docs in self.corpus_by_product.items():
            for idx, document in enumerate(docs, start=1):
                cleaned_document = str(document or "").strip()
                if not cleaned_document:
                    continue

                chunks = chunk_text(cleaned_document, max_tokens=350, overlap_tokens=50)
                for chunk in chunks or [cleaned_document]:
                    self.chunk_records.append(
                        ChunkRecord(
                            chunk=chunk,
                            source=f"{product}_{idx:03d}",
                            product=product,
                        )
                    )

        documents = [record.chunk for record in self.chunk_records]
        print(f"Total documents loaded: {len(documents)}")
        if not documents:
            raise ValueError("No support documents loaded for retrieval.")

        self.doc_matrix = self.vectorizer.fit_transform(documents)

    def retrieve(
        self, query: str, product_area: str | None = None, top_k: int = 3
    ) -> Tuple[List[Dict[str, object]], float]:
        """Apply intent filter, score, rerank by intent overlap, and return top matches."""
        if self.doc_matrix is None or not self.chunk_records:
            return [], 0.0

        top_k = 3
        query_vec = self.vectorizer.transform([query or ""])
        similarity_scores = cosine_similarity(query_vec, self.doc_matrix)[0]

        candidate_indices = list(range(len(self.chunk_records)))
        if product_area and product_area != "General":
            filtered = [
                i
                for i in candidate_indices
                if self.chunk_records[i].product.lower() == product_area.lower()
            ]
            if filtered:
                candidate_indices = filtered

        if len(candidate_indices) < top_k:
            seen = set(candidate_indices)
            candidate_indices.extend(
                idx for idx in range(len(self.chunk_records)) if idx not in seen
            )

        scored = []
        for idx in candidate_indices:
            score = float(similarity_scores[idx])
            scored.append((idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        top_docs: List[Dict[str, object]] = []
        for idx, score in scored[:top_k]:
            record = self.chunk_records[idx]
            top_docs.append(
                {
                    "chunk": record.chunk,
                    "source": record.source,
                    "tfidf_score": score,
                    "semantic_score": score,
                    "final_score": score,
                }
            )

        # PROBLEM 3 FIX: Filter chunks by intent (verb+noun) before scoring
        intent_filtered_chunks = filter_by_intent(query, [doc["chunk"] for doc in top_docs])
        top_docs = [doc for doc in top_docs if doc["chunk"] in intent_filtered_chunks]

        # PROBLEM 1 FIX: Re-rank by intent overlap + action verb presence
        top_docs = rerank(query, top_docs)

        top_score = float(top_docs[0]["final_score"]) if top_docs else 0.0
        return top_docs, top_score
