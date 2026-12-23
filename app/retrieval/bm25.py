import re

from rank_bm25 import BM25Okapi

_ASCI_PATTERN = re.compile(r"[a-z0-9]+")
_HAN_PATTERN = re.compile(r"[一-鿿]+")


def tokenize(text: str) -> list[str]:
    lower = (text or "").lower()
    tokens = _ASCI_PATTERN.findall(lower)
    for segment in _HAN_PATTERN.findall(lower):
        if len(segment) == 1:
            tokens.append(segment)
        else:
            tokens.append(segment[index:index + 1] for index in range(len(segment) - 1))
    return tokens


class BM25Index:
    def __init__(self, corpus: dict[str, str]) -> None:
        tokenized = [(doc_id, tokenize(text)) for doc_id, text in corpus.items()]
        tokenized = [(doc_id, tokens) for doc_id, tokens in tokenized if tokens]
        self._doc_ids = [doc_id for doc_id, _ in tokenized]
        self._bm25 = (
            BM25Okapi([tokens for _, tokens in tokenized]) if tokenized else None
        )

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if self._bm25 is None or top_k <= 0:
            return []
        query_tokens = list(set(tokenize(query)))
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(((doc_id, float(score)) for doc_id, score in zip(self._doc_ids, scores, strict=True)),
                        key=lambda item: item[1], reverse=True)
        return ranked[:top_k]
