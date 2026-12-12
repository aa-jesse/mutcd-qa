"""Hybrid retrieval over MUTCD paragraph chunks.

Three modes:
  bm25   keyword search (no model download needed)
  dense  sentence embeddings (BAAI/bge-small-en-v1.5 by default)
  hybrid reciprocal rank fusion of bm25 and dense

Results come back at two levels: paragraph chunks and whole sections
(a section's score is the best score of its chunks).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60
SECTION_ID_RE = re.compile(r"\b(\d[A-Z]\.\d{2})\b", re.I)

STOP = set("""a an the of to in on for and or is are be by with as at from that this which
shall should may can when where what how does do if it its into than then there these those
any all not no use used using required""".split())
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


# common field shorthand -> MUTCD wording (applied to queries only)
ACRONYMS = {
    "phb": "pedestrian hybrid beacon", "hawk": "pedestrian hybrid beacon",
    "rrfb": "rectangular rapid flashing beacon", "aps": "accessible pedestrian signal",
    "ttc": "temporary traffic control", "cms": "changeable message sign",
    "pcms": "portable changeable message sign", "rtor": "right turn on red",
    "ntor": "no turn on red", "sharrow": "shared-lane marking", "sharrows": "shared-lane marking",
    "lpi": "leading pedestrian interval", "twltl": "two-way left-turn lane",
    "hov": "high-occupancy vehicle", "etc": "electronic toll collection",
    "lrt": "light rail transit", "ped": "pedestrian", "peds": "pedestrians", "bike": "bicycle",
    "bikes": "bicycles", "afad": "automated flagger assistance device",
}


def expand_query(q: str) -> str:
    extra = [ACRONYMS[w] for w in re.findall(r"[a-z]+", q.lower()) if w in ACRONYMS]
    return q + (" " + " ".join(extra) if extra else "")


def stem(t: str) -> str:
    for suf in ("ings", "ing", "ies", "es", "s", "ed"):
        if len(t) > 4 and t.endswith(suf) and not re.search(r"\d", t):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


@dataclass
class Hit:
    chunk: dict
    score: float


class Retriever:
    def __init__(self, chunks_path: Path | str = "data/chunks.jsonl", mode: str = "hybrid",
                 model_name: str = DEFAULT_MODEL, emb_path: Path | str = "data/embeddings.npy"):
        self.chunks = [json.loads(l) for l in Path(chunks_path).read_text(encoding="utf-8").splitlines()]
        self.mode = mode
        docs = [f"{c['section']} {c['title']} {c['title']} {c['text']}" for c in self.chunks]
        self.bm25 = BM25Okapi([tokenize(d) for d in docs])
        self.model = None
        self.emb = None
        if mode in ("dense", "hybrid"):
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            emb_path = Path(emb_path)
            if emb_path.exists() and np.load(emb_path).shape[0] == len(docs):
                self.emb = np.load(emb_path)
            else:
                texts = [f"Section {c['section']} {c['title']} ({c['type']}): {c['text']}" for c in self.chunks]
                self.emb = self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                             show_progress_bar=True).astype(np.float32)
                np.save(emb_path, self.emb)

    # ranking helpers -------------------------------------------------
    def _bm25_rank(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)))

    def _dense_rank(self, query: str) -> np.ndarray:
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        return self.emb @ q

    @staticmethod
    def _rrf(*score_lists: np.ndarray) -> np.ndarray:
        fused = np.zeros_like(score_lists[0], dtype=float)
        for s in score_lists:
            ranks = np.empty(len(s), dtype=int)
            ranks[np.argsort(-s)] = np.arange(1, len(s) + 1)
            fused += 1.0 / (RRF_K + ranks)
        return fused

    def scores(self, query: str) -> np.ndarray:
        query = expand_query(query)
        if self.mode == "bm25":
            s = self._bm25_rank(query)
        elif self.mode == "dense":
            s = self._dense_rank(query)
        else:
            s = self._rrf(self._bm25_rank(query), self._dense_rank(query))
        # a section number typed in the query is a direct lookup
        ids = {m.upper() for m in SECTION_ID_RE.findall(query)}
        if ids:
            bonus = np.array([c["section"] in ids for c in self.chunks], dtype=float)
            s = s + bonus * (s.max() - s.min() + 1)
        return s

    # public API --------------------------------------------------------
    def search(self, query: str, k: int = 5) -> list[Hit]:
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [Hit(self.chunks[i], float(s[i])) for i in top]

    def search_sections(self, query: str, k: int = 5, per_section: int = 3) -> list[dict]:
        """Rank sections by their best chunk; return the top chunks for each."""
        s = self.scores(query)
        order = np.argsort(-s)
        sections: dict[str, dict] = {}
        for i in order:
            c = self.chunks[i]
            sec = sections.get(c["section"])
            if sec is None:
                if len(sections) >= k:
                    continue
                sec = sections[c["section"]] = {"section": c["section"], "title": c["title"],
                                                "score": float(s[i]), "chunks": []}
            if len(sec["chunks"]) < per_section:
                sec["chunks"].append(c)
            if len(sections) >= k and all(len(v["chunks"]) >= per_section for v in sections.values()):
                break
        return list(sections.values())
