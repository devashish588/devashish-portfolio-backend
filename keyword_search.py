"""
keyword_search.py — small BM25 keyword index over the knowledge-base chunks.

Dense retrieval with a small embedding model is weak at exact names: for
"What projects has he built with LangGraph and FastAPI?" it returned the skills
list and an unrelated tech stack, not Applyr or the FastAPI projects, so the
model answered "I don't have that info". This index finds chunks that literally
contain the rare terms in the question (tool names, project names), and main.py
adds the best of them to the dense results (hybrid retrieval).

Pure Python, no extra dependencies; tested in tests/keyword_search_test.py.
"""

from __future__ import annotations

import math
import re
from collections import Counter

# words like "fastapi", "node.js", "c++", "scikit-learn", "rlhf/sft" → kept whole and split
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*[a-z0-9+#]|[a-z0-9]")

_STOP = set(
    """a an and are as at be been but by can could did do does for from had has have he her his how i
    if in into is it its me my of on or our she so than that the their them then there these they this
    to was we were what when where which who whom why will with would you your about any all also
    devashish bose devashish's him project projects built build building made make use used uses using
    work worked working tell show list give know""".split()
)


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for t in _TOKEN.findall(text.lower()):
        t = t.strip(".-")
        if not t or t in _STOP:
            continue
        out.append(t)
        # also index the parts of "node.js" / "scikit-learn" / "rlhf/sft"-style tokens
        if any(c in t for c in ".-"):
            out.extend(p for p in re.split(r"[.\-]", t) if p and p not in _STOP)
    return out


# Lines that list a project's tools: a term there says "built with", not just "mentioned".
_STACK_LINE = re.compile(r"^\s*(tech(nical)?\s*stack|stack|technologies|tools)\s*:", re.IGNORECASE)
STACK_WEIGHT = 3


def weighted_terms(text: str) -> Counter:
    """Term counts for a chunk, with tech-stack lines counted STACK_WEIGHT times (BM25F-style)."""
    c: Counter = Counter()
    for line in text.splitlines():
        w = STACK_WEIGHT if _STACK_LINE.match(line) else 1
        for t in tokenize(line):
            c[t] += w
    return c


class KeywordIndex:
    """BM25 over a fixed list of chunks. `items` are any objects; `texts` their text."""

    def __init__(self, items: list, texts: list[str], k1: float = 1.4, b: float = 0.75):
        self.items = items
        self.docs = [weighted_terms(t) for t in texts]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        self.k1, self.b = k1, b
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        # BM25+ style idf, always positive
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def _term_score(self, t: str, i: int) -> float:
        f = self.docs[i].get(t, 0)
        if not f:
            return 0.0
        ln = self.lens[i]
        return self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))

    def scores(self, query: str) -> list[float]:
        terms = [t for t in set(tokenize(query)) if t in self.idf]
        return [sum(self._term_score(t, i) for t in terms) for i in range(len(self.docs))]

    def search(self, query: str, limit: int = 4, min_score: float = 1.0) -> list:
        """Up to `limit` items, taken in turn from each query term's best matches.

        Round-robin across terms (rarest term first) so "LangGraph and FastAPI"
        returns chunks for both tools instead of whichever is mentioned most.
        """
        terms = sorted({t for t in tokenize(query) if t in self.idf}, key=lambda t: -self.idf[t])
        lists = []
        for t in terms:
            sc = [(self._term_score(t, i), i) for i in range(len(self.docs))]
            ranked = [i for s, i in sorted(sc, reverse=True) if s >= min_score]
            if ranked:
                lists.append(ranked)
        out: list[int] = []
        depth = 0
        while len(out) < limit and any(depth < len(l) for l in lists):
            for l in lists:
                if depth < len(l) and l[depth] not in out:
                    out.append(l[depth])
                    if len(out) >= limit:
                        break
            depth += 1
        return [self.items[i] for i in out]


def merge(dense: list, extra: list, key, limit: int) -> list:
    """Dense results first, then keyword hits not already present, up to `limit`."""
    seen = set()
    out = []
    for d in list(dense) + list(extra):
        k = key(d)
        if k in seen:
            continue
        seen.add(k)
        out.append(d)
        if len(out) >= limit:
            break
    return out
