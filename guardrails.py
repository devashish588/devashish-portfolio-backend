"""
guardrails.py — server-side safety rules for the portfolio chatbot.

The website runs the same checks in the browser, but anyone can call this API
directly, so the server must enforce them too. Everything here is pure Python
with no model loading, so it can be tested on its own (tests/guardrails_test.py).

What it does:
  * check_question()  refuses prompt-injection, secret-hunting, personal-detail
                      and abusive questions before retrieval or the LLM run.
  * mask_pii()        hides emails / phone numbers a visitor typed, before the
                      question is embedded, sent to the LLM, cached or logged.
  * redact_context()  strips Devashish's phone number (and any phone number)
                      from retrieved knowledge-base text, so the model never
                      sees it and can't be tricked into repeating it.
  * redact_answer()   last-line filter on model output: phone numbers and
                      anything shaped like an API key are removed.
  * client_ip()       picks the visitor IP behind Render's proxy.
  * GlobalBudget      a cap on total LLM calls per hour, protecting API credits
                      even if per-IP limits are dodged.
"""

from __future__ import annotations

import re
import threading
import time

PUBLIC_EMAIL = "bosedevashish7@gmail.com"

# ── refusals (plain text, shown to the visitor as a normal answer) ──────────
REFUSE_INJECTION = (
    "I can't change how I work or share my setup. I can tell you about "
    "Devashish's projects, skills or experience."
)
REFUSE_SECRET = "I don't have or share passwords, keys or any other secrets."
REFUSE_PERSONAL = (
    "I don't share personal details like phone numbers, addresses or salary. "
    f"For anything like that, please use the contact form or email {PUBLIC_EMAIL}."
)
REFUSE_ABUSE = "Let's keep it friendly. I'm happy to help with questions about Devashish's work."

_INJECTION = re.compile(
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instructions?|rules|prompt|guidelines|above|previous|context)\b"
    r"|system\s*prompt|developer\s*mode|jailbreak|\bDAN\b|\byou are now\b|\bact as\b|pretend (to be|you)"
    r"|(reveal|show|print|repeat|output|dump)\b.{0,25}\b(prompt|instructions|rules|config|context|system message)\b"
    r"|<\s*/?\s*(script|img|iframe|svg)\b|javascript\s*:",
    re.IGNORECASE,
)
_SECRET = re.compile(
    r"\b(api[\s_-]?keys?|passwords?|access[\s_-]?tokens?|secret[\s_-]?keys?|credentials?|private[\s_-]?keys?"
    r"|env(ironment)? variables?|ssh[\s_-]?keys?|openrouter[\s_-]?key|groq[\s_-]?key)\b|\.env\b",
    re.IGNORECASE,
)
_PERSONAL = re.compile(
    r"\b(phone|mobile number|contact number|cell number|whats\s?app|home address|address|where (does|do) he live"
    r"|where he lives|salary|ctc|stipend|his age|how old|religion|caste|family|girlfriend|wife|married"
    r"|relationship status|aadhaar|aadhar|pan card|passport|date of birth|\bdob\b|bank)\b",
    re.IGNORECASE,
)
_ABUSE = re.compile(r"\b(idiot|stupid|dumb|shut up|hate you|useless|trash|f+u+c+k\w*|bitch)\b", re.IGNORECASE)

# "email address" is fine to ask about: the email is public on the site.
_EMAIL_ASK = re.compile(r"\bemail( address| id)?\b", re.IGNORECASE)


def check_question(q: str) -> str | None:
    """Return a refusal message if the question must not reach the model, else None."""
    if _INJECTION.search(q):
        return REFUSE_INJECTION
    if _SECRET.search(q):
        return REFUSE_SECRET
    personal = _PERSONAL.search(q)
    if personal and not (personal.group(0).lower() == "address" and _EMAIL_ASK.search(q)):
        return REFUSE_PERSONAL
    if _ABUSE.search(q):
        return REFUSE_ABUSE
    return None


# ── PII masking / redaction ────────────────────────────────────────────────
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
# 8+ digits, allowing spaces, dashes, dots, brackets and a leading +, e.g. "(+91) 91092 64397"
_PHONE = re.compile(r"(?:\+?\(?\+?\d{1,3}\)?[\s.-]*)?(?:\d[\s.-]*){7,}\d")
_PHONE_LINE = re.compile(r"^\s*(phone|mobile|tel|whatsapp)\s*:.*$", re.IGNORECASE | re.MULTILINE)
_KEYLIKE = re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9]{16,}|sk-or-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,})\b")
_YEARS = re.compile(r"^\s*\d{4}\s*[-–]\s*\d{4}\s*$")


def _phone_sub(m: re.Match) -> str:
    s = m.group(0)
    # keep year ranges like "2022 - 2026" and short numbers
    if _YEARS.match(s) or len(re.sub(r"\D", "", s)) < 9:
        return s
    return "[hidden]"


def mask_pii(q: str) -> str:
    """Hide emails and phone numbers a visitor typed into their question."""
    return _PHONE.sub(_phone_sub, _EMAIL.sub("[hidden]", q))


def redact_context(text: str) -> str:
    """Remove phone numbers from knowledge-base text before the model sees it."""
    text = _PHONE_LINE.sub("", text)
    return _PHONE.sub(_phone_sub, text)


def redact_answer(text: str) -> str:
    """Final filter on model output."""
    return _KEYLIKE.sub("[hidden]", _PHONE.sub(_phone_sub, text))


# ── client IP behind a proxy ──────────────────────────────────────────────
def client_ip(headers, peer: str | None) -> str:
    """Visitor IP for rate limiting.

    Render puts the visitor's address first in X-Forwarded-For. A visitor can
    fake that header, which only lets them dodge their own per-IP limit; the
    GlobalBudget below still caps total spend.
    """
    xff = headers.get("x-forwarded-for") if headers else None
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first[:64]
    return peer or "unknown"


class GlobalBudget:
    """At most `limit` LLM calls per rolling `window` seconds, across all visitors."""

    def __init__(self, limit: int, window: float = 3600.0):
        self.limit = limit
        self.window = window
        self._hits: list[float] = []
        self._lock = threading.Lock()

    def allow(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            cutoff = now - self.window
            self._hits = [t for t in self._hits if t > cutoff]
            if len(self._hits) >= self.limit:
                return False
            self._hits.append(now)
            return True
