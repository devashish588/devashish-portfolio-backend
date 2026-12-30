"""Tests for keep_alive.py. Run from the repo root:

    python -m unittest discover -s tests -p "*_test.py"
"""

import asyncio
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import keep_alive as k  # noqa: E402


class PingUrl(unittest.TestCase):
    def test_uses_render_url_on_render(self):
        env = {"RENDER_EXTERNAL_URL": "https://bot.onrender.com/"}
        self.assertEqual(k.ping_url(env), "https://bot.onrender.com/health")

    def test_explicit_url_wins(self):
        env = {"RENDER_EXTERNAL_URL": "https://bot.onrender.com", "KEEP_ALIVE_URL": "http://x/health"}
        self.assertEqual(k.ping_url(env), "http://x/health")

    def test_off_render_does_nothing(self):
        self.assertIsNone(k.ping_url({}))

    def test_default_interval_is_ten_minutes(self):
        self.assertEqual(k.interval_seconds({}), 600)
        self.assertEqual(k.interval_seconds({"KEEP_ALIVE_SECONDS": "5"}), 5)


class Run(unittest.TestCase):
    def test_keeps_pinging_after_a_failure(self):
        calls = []

        def fake_get(url):
            calls.append(url)
            if len(calls) == 1:
                raise OSError("network down")
            return 200

        async def go():
            with mock.patch.object(k, "_get", fake_get):
                task = asyncio.create_task(k.run("http://x/health", 0.01))
                await asyncio.sleep(0.1)
                task.cancel()

        asyncio.run(go())
        self.assertGreaterEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
