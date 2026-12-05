"""references.py -- trusted reference passages for grounding the editor.

A subject's reference folder (e.g. references/cloud-computing/, filled by
references/fetch_references.py) holds openly licensed documents as .txt
files whose first line is "Source: <url>". They are split into passages of
about PASSAGE_WORDS words and searched by meaning with the same retrieval
embedding model the pipeline already uses.

Multi-hop use:
  fact-check  slide -> each bullet (one claim) -> its closest passages ->
              judged against them, citing the source
  writer      gap title + student questions -> closest passages -> the
              named system's real mechanism, in its own terms

Nothing here calls an LLM. Without a reference folder everything works as
before, ungrounded.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

PASSAGE_WORDS = 120
OVERLAP_WORDS = 30
# Passages below this similarity are left out: an unrelated passage tells the
# fact-check nothing and makes "no reference covers it" look like evidence.
MIN_SCORE = 0.55


@dataclass
class Passage:
    source: str  # URL (or file name when the file has no Source line)
    name: str  # file stem, short label for citations
    text: str
    score: float = 0.0


def _passages_of(path: Path) -> List[Passage]:
    raw = path.read_text(encoding="utf-8")
    source = path.stem
    match = re.match(r"Source:\s*(\S+)", raw)
    if match:
        source = match.group(1)
    body = re.sub(r"\A(?:(?:Source|License):[^\n]*\n)+", "", raw).strip()
    words = body.split()
    step = PASSAGE_WORDS - OVERLAP_WORDS
    out = []
    for start in range(0, max(len(words), 1), step):
        chunk = " ".join(words[start:start + PASSAGE_WORDS])
        if len(chunk.split()) >= 20:
            out.append(Passage(source=source, name=path.stem, text=chunk))
        if start + PASSAGE_WORDS >= len(words):
            break
    return out


class ReferenceStore:
    def __init__(self, folder, embedding_model=None, cache_dir: Optional[Path] = None):
        self.folder = Path(folder)
        self.passages: List[Passage] = []
        for path in sorted(self.folder.glob("*.txt")):
            self.passages.extend(_passages_of(path))
        if not self.passages:
            raise ValueError(f"no reference passages in {self.folder}")
        if embedding_model is None:
            from common.embeddings.retrieval import RetrievalEmbeddingModel

            embedding_model = RetrievalEmbeddingModel()
        self.model = embedding_model
        self.vectors = self._embeddings(cache_dir)

    def _embeddings(self, cache_dir: Optional[Path]) -> np.ndarray:
        """Passage vectors, cached by the content of every passage and the model."""
        digest = hashlib.sha256(json.dumps([getattr(self.model, "name", "?")] + [p.text for p in self.passages])
                                .encode("utf-8")).hexdigest()[:16]
        cache = (cache_dir or self.folder / ".cache") / f"passages-{digest}.npy"
        if cache.exists():
            return np.load(cache)
        vectors = np.asarray(self.model.embed([p.text for p in self.passages]), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
        return vectors

    def search(self, query: str, k: int = 3, min_score: float = MIN_SCORE) -> List[Passage]:
        if not query.strip():
            return []
        q = np.asarray(self.model.embed_query([query])[0], dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-12
        scores = self.vectors @ q
        out = []
        for i in np.argsort(-scores)[: k * 3]:
            p = self.passages[i]
            if scores[i] < min_score or any(o.text == p.text for o in out):
                continue
            out.append(Passage(p.source, p.name, p.text, float(scores[i])))
            if len(out) == k:
                break
        return out


def evidence_block(groups: List[tuple], max_words: int = 900) -> str:
    """Numbered passages for a prompt, each once, under a word budget
    (halved on Groq, whose free tier refuses requests over 8000 tokens).
    `groups`: (label, passages) pairs, e.g. one per bullet."""
    from common.llm_provider import GROQ, current_provider

    if current_provider() == GROQ:
        max_words //= 2
    seen, lines, used = {}, [], 0
    for label, passages in groups:
        refs = []
        for p in passages:
            if p.text not in seen:
                words = len(p.text.split())
                if used + words > max_words:
                    continue
                used += words
                seen[p.text] = len(seen) + 1
                lines.append(f"[R{seen[p.text]}] ({p.name}) {p.text}")
            refs.append(f"R{seen[p.text]}")
        if label is not None and refs:
            lines.append(f"  -> closest to {label}: {', '.join(refs)}")
    return "\n".join(lines)


def fit_prompt(make_user, system: str, max_tokens: int, start_words: int, min_words: int = 120) -> str:
    """The user prompt with as much reference evidence as fits the request
    budget. `make_user(words)` builds the prompt with at most `words` words of
    passages (0 = none). On Groq's free tier (8000 tokens per request) a large
    topic's writer prompt plus full evidence came to 8230 and was refused, so
    the evidence shrinks until the request fits, and goes only as a last resort."""
    from .harness import HarnessPolicy, estimate_tokens

    limit = HarnessPolicy.from_env().max_request_tokens
    words = start_words
    while words >= min_words:
        user = make_user(words)
        if estimate_tokens(system, user, max_tokens) <= limit:
            return user
        words = int(words * 0.7)
    return make_user(0)


_STORES: dict = {}


def load(folder) -> Optional[ReferenceStore]:
    """One store per folder per process; None if the folder has no references."""
    if not folder:
        return None
    key = str(Path(folder).resolve())
    if key not in _STORES:
        try:
            _STORES[key] = ReferenceStore(folder)
        except (FileNotFoundError, ValueError):
            _STORES[key] = None
    return _STORES[key]
