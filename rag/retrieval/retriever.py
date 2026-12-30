import json
import math
import re
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


INDEX_FILE = Path("rag/embeddings/faiss.index")
METADATA_FILE = Path("rag/embeddings/metadata.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SIMILARITY_THRESHOLD = 0.30
RAG_QUERY_EXPANSION = (
    "Retrieval augmented generation pipeline: documents, chunks, "
    "embeddings, vector index, language model"
)


KEYWORD_FALLBACK_MIN_MATCHES = 3
KEYWORD_FALLBACK_MIN_COVERAGE = 0.50
KEYWORD_FALLBACK_MIN_COSINE_SCORE = 0.18

_KEYWORD_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-@][a-z0-9]+)*")
_KEYWORD_STOPWORDS = frozenset("""
a an the is are was were be been being do does did how what which
who why when where according to from in on at of for by with and or
that this it its into their them they then each if internal knowledge
base many number count calculate calculation multiply multiplied
squared square lists listed list describes describe used use using
can could should would about
""".split())


def expand_rag_query(query: str) -> str | None:
    """Return a domain-specific fallback for RAG queries, otherwise None."""
    if not re.search(
        r"\bRAG\b|retrieval[- ]augmented generation",
        query,
        re.IGNORECASE,
    ):
        return None

    technical_term_patterns = (
        r"\bdocuments?\b",
        r"\bchunks?\b",
        r"\bembeddings?\b",
        r"\bvector index\b",
        r"\blanguage model\b",
    )

    already_has_domain_terms = all(
        re.search(pattern, query, re.IGNORECASE)
        for pattern in technical_term_patterns
    )

    if not already_has_domain_terms:
        return f"{query.strip()} {RAG_QUERY_EXPANSION}"

    return None



def has_sufficient_query_evidence(query: str, results: list[dict]) -> list[dict]:
    """Reject passages that lack the evidence type requested by the query."""
    normalized_query = query.casefold()

    optimizer_question = bool(
        re.search(r"\boptimizers?\b", normalized_query)
    )
    gpu_training_count_question = bool(
        re.search(r"\bhow many\b", normalized_query)
        and re.search(r"\bgpus?\b", normalized_query)
        and re.search(r"\btrain(?:ed|ing)?\b", normalized_query)
    )

    if not optimizer_question and not gpu_training_count_question:
        return results

    optimizer_names = re.compile(
        r"\b(?:adamw?|sgd|adafactor|lion|lamb|rmsprop|adagrad|"
        r"adadelta|nadam|ftrl)\b",
        re.IGNORECASE,
    )
    gpu_count = re.compile(
        r"\b\d[\d,]*\s+(?:nvidia\s+)?gpus?\b",
        re.IGNORECASE,
    )
    training_context = re.compile(
        r"\b(?:train|trained|training|pretrain|pretrained|pretraining)\b",
        re.IGNORECASE,
    )

    filtered = []

    for result in results:
        text = result.get("text", "")

        if optimizer_question and not optimizer_names.search(text):
            continue

        if gpu_training_count_question:
            if not gpu_count.search(text) or not training_context.search(text):
                continue

        filtered.append(result.copy())

    for rank, result in enumerate(filtered, start=1):
        result["rank"] = rank

    return filtered



class Retriever:
    def __init__(
        self,
        index_file: Path = INDEX_FILE,
        metadata_file: Path = METADATA_FILE,
        model_name: str = MODEL_NAME,
    ):
        self.model = SentenceTransformer(model_name)

        self.index = faiss.read_index(str(index_file))

        with metadata_file.open("r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    def _retrieve_once(
        self,
        query: str,
        top_k: int,
        similarity_threshold: float,
    ) -> list[dict]:
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        candidate_k = min(top_k * 3, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            candidate_k,
        )

        candidates = []

        for score, index_id in zip(scores[0], indices[0]):
            if index_id < 0:
                continue

            score = float(score)

            if score < similarity_threshold:
                continue

            chunk = self.metadata[index_id].copy()
            chunk["score"] = score
            candidates.append(chunk)

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        # First select the strongest candidate from each document.
        selected = []
        seen_documents = set()

        for position, candidate in enumerate(candidates):
            document_id = candidate.get("document_id")
            source = candidate.get("source")

            if document_id:
                document_key = ("document_id", document_id)
            elif source:
                document_key = ("source", source)
            else:
                document_key = ("unique", position)

            if document_key in seen_documents:
                continue

            seen_documents.add(document_key)
            selected.append(candidate)

            if len(selected) == top_k:
                break

        # Fill remaining slots with the strongest unused chunks.
        selected_ids = {id(item) for item in selected}

        if len(selected) < top_k:
            for candidate in candidates:
                if id(candidate) in selected_ids:
                    continue

                selected.append(candidate)
                selected_ids.add(id(candidate))

                if len(selected) == top_k:
                    break

        selected.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        for rank, chunk in enumerate(selected, start=1):
            chunk["rank"] = rank

        return selected

    def _retrieve_keyword_fallback(
        self,
        query: str,
        top_k: int,
        similarity_threshold: float,
    ) -> list[dict]:
        """Rescue exact technical queries when semantic retrieval misses.

        At least three distinct query terms must match, covering at least
        half of the meaningful query. The supplied cosine threshold is
        applied before lexical filtering. Original cosine scores are kept.
        """
        query_terms = {
            term
            for term in _KEYWORD_TOKEN_PATTERN.findall(query.casefold())
            if term not in _KEYWORD_STOPWORDS
        }

        if len(query_terms) < KEYWORD_FALLBACK_MIN_MATCHES:
            return []

        raw_results = self._retrieve_once(
            query,
            top_k=max(1, self.index.ntotal),
            similarity_threshold=similarity_threshold,
        )

        candidates = []

        for result in raw_results:
            document_terms = {
                term
                for term in _KEYWORD_TOKEN_PATTERN.findall(
                    result.get("text", "").casefold()
                )
                if term not in _KEYWORD_STOPWORDS
            }

            matched_terms = query_terms & document_terms
            coverage = len(matched_terms) / len(query_terms)

            if (
                len(matched_terms) >= KEYWORD_FALLBACK_MIN_MATCHES
                and coverage >= KEYWORD_FALLBACK_MIN_COVERAGE
            ):
                candidate = result.copy()
                candidate["retrieval_method"] = "keyword_fallback"
                candidate["lexical_match_count"] = len(matched_terms)
                candidate["lexical_coverage"] = round(coverage, 4)
                candidate["lexical_matches"] = sorted(matched_terms)
                candidates.append(candidate)

        # Keep cosine similarity as the primary ranking signal among
        # candidates that passed the lexical evidence gate.
        candidates.sort(
            key=lambda item: (
                item["score"],
                item["lexical_coverage"],
                item["lexical_match_count"],
            ),
            reverse=True,
        )

        for rank, candidate in enumerate(candidates[:top_k], start=1):
            candidate["rank"] = rank

        return candidates[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer")

        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
        ):
            raise TypeError("similarity_threshold must be a number")

        try:
            threshold_is_finite = math.isfinite(similarity_threshold)
        except OverflowError:
            threshold_is_finite = False

        if not threshold_is_finite:
            raise ValueError("similarity_threshold must be finite")

        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be between -1.0 and 1.0"
            )

        results = self._retrieve_once(
            query.strip(),
            top_k,
            similarity_threshold,
        )
        results = has_sufficient_query_evidence(query, results)
        if results:
            return results

        # Query expansion retains the configured semantic threshold.
        expanded_query = expand_rag_query(query)
        if expanded_query is not None:
            expanded_results = self._retrieve_once(
                expanded_query,
                top_k,
                similarity_threshold,
            )
            expanded_results = has_sufficient_query_evidence(
                query, expanded_results
            )
            if expanded_results:
                return expanded_results

        # The standard 0.30 semantic threshold may use the separate
        # keyword fallback floor. Stricter custom thresholds are respected.
        fallback_threshold = (
            KEYWORD_FALLBACK_MIN_COSINE_SCORE
            if similarity_threshold == DEFAULT_SIMILARITY_THRESHOLD
            else max(
                KEYWORD_FALLBACK_MIN_COSINE_SCORE,
                similarity_threshold,
            )
        )

        fallback_results = self._retrieve_keyword_fallback(
            query.strip(),
            top_k,
            fallback_threshold,
        )
        return has_sufficient_query_evidence(query, fallback_results)


def main() -> None:
    retriever = Retriever()

    queries = [
        "How does QLoRA reduce GPU memory usage?",
        "How do you measure LLM inference performance?",
        "What is retrieval augmented generation?",
    ]

    for query in queries:
        print()
        print("=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)

        results = retriever.retrieve(query, top_k=2)

        for result in results:
            print()
            print(
                f"#{result['rank']} "
                f"score={result['score']:.4f} "
                f"source={result['source']} "
                f"chunk={result['chunk_id']}"
            )
            print(result["text"])


if __name__ == "__main__":
    main()
