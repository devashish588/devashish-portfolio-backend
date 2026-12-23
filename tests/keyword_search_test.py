"""Tests for keyword_search.py. Run: python -m unittest discover -s tests -p "*_test.py" """

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from keyword_search import KeywordIndex, merge, tokenize  # noqa: E402

CHUNKS = [
    "TECHNICAL SKILLS:\nPython, FastAPI, Flask, Django, LangChain, LangGraph, PostgreSQL, React",
    "PROJECT 2: APPLYR\nDescription: multi-agent job application system.\nTech Stack: LangGraph, Flask, PostgreSQL, React",
    "PROJECT 3: RAG DOCUMENT SEARCH ENGINE\nDescription: hybrid retrieval with reranking.\nTech Stack: FastAPI, LangChain, ChromaDB, BM25",
    "PROJECT 5: SLOTZERO\nDescription: appointment booking without double bookings.\nTech Stack: FastAPI, SQLite, Jinja2, pytest",
    "EDUCATION:\nB.Tech in Internet of Things, MITS Gwalior, 2022 - 2026",
    "PROFESSIONAL SUMMARY:\nBuilds Python backends for LLM apps with LangGraph agents and RAG.",
]


class Tokenize(unittest.TestCase):
    def test_keeps_tool_names_and_drops_filler(self):
        toks = tokenize("What projects has he built with LangGraph and FastAPI?")
        self.assertEqual(toks, ["langgraph", "fastapi"])

    def test_dotted_names(self):
        self.assertIn("node.js", tokenize("Built with Node.js"))
        self.assertIn("node", tokenize("Built with Node.js"))


class Search(unittest.TestCase):
    def setUp(self):
        self.idx = KeywordIndex(list(range(len(CHUNKS))), CHUNKS)

    def test_two_tools_get_projects_for_both(self):
        hits = self.idx.search("What projects has he built with LangGraph and FastAPI?", limit=4)
        self.assertIn(1, hits)  # Applyr (LangGraph)
        self.assertTrue({2, 3} & set(hits))  # a FastAPI project

    def test_tech_stack_line_beats_passing_mention(self):
        hits = self.idx.search("LangGraph", limit=1)
        self.assertEqual(hits, [1])  # Applyr's stack, not the summary's mention

    def test_no_matching_terms_no_hits(self):
        self.assertEqual(self.idx.search("Is he a good cook?"), [])

    def test_single_topic(self):
        self.assertEqual(self.idx.search("What is his education?")[0], 4)


class Merge(unittest.TestCase):
    def test_dense_first_dedup_and_cap(self):
        self.assertEqual(merge(["a", "b"], ["b", "c", "d"], key=lambda x: x, limit=3), ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
