"""A deterministic, local loopback embedding provider for the semantic-search tests.

Not a timing fixture (the existing ``openai-compatible`` servers used
elsewhere in this suite return zero vectors and stay exactly as they
are) -- this one returns finite, non-zero, input-dependent vectors, with
a small fixed vocabulary that gives stated positive and negative
cosine similarities between named words, so a semantic-search test can
assert a query with zero word overlap with stored content still finds
it through the vector arm alone.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import re
import threading
from typing import Self

_DIMENSION = 8

#: Hand-assigned base vectors for a handful of words: "cats" and "feline"
#: share one (cosine +1 between them), "dogs" is its exact opposite
#: (cosine -1 from "cats"/"feline"), and "paris"/"tokyo" form a second,
#: orthogonal pair the same way.
_ANCHOR_VECTORS: dict[str, tuple[float, ...]] = {
    "cats": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "feline": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "kitten": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "dogs": (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "canine": (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "paris": (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "tokyo": (0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
}

_WORD_RE = re.compile(r"[a-z]+")


def _fallback_vector(word: str) -> tuple[float, ...]:
    """A deterministic, input-dependent vector for a word outside the fixed vocabulary.

    Hashed into the dimensions the anchor words never use (index 2
    onward), so an unknown word never contributes to the anchor pairs'
    own stated similarities.
    """
    digest = hashlib.sha256(word.encode("utf-8")).digest()
    values = [float(b) / 255.0 for b in digest[: _DIMENSION - 2]]
    return (0.0, 0.0, *values)


def embed_text(text: str) -> list[float]:
    """Embed ``text`` deterministically: finite, non-zero, input-dependent.

    The sum of each of its known words' anchor vectors, plus a
    deterministic fallback contribution for every word (known or not),
    then L2-normalised. The fallback contribution guarantees the result
    is never the zero vector and always depends on the input, even for
    text containing no anchor word at all.
    """
    words = _WORD_RE.findall(text.lower())
    total = [0.0] * _DIMENSION
    for word in words or [text]:
        anchor = _ANCHOR_VECTORS.get(word)
        contribution = anchor if anchor is not None else _fallback_vector(word)
        for i, value in enumerate(contribution):
            total[i] += value
    norm = math.sqrt(sum(value * value for value in total))
    if norm == 0.0:
        # Every word's own contribution happened to cancel out exactly;
        # unreachable for a non-empty text in practice, but kept so the
        # "never zero" promise holds unconditionally.
        total = list(_fallback_vector(text))
        norm = math.sqrt(sum(value * value for value in total))
    return [value / norm for value in total]


class LoopbackEmbeddingServer:
    """A local HTTP server speaking the OpenAI embeddings API shape, backed by ``embed_text``."""

    def __init__(self) -> None:
        self.request_log: list[list[str]] = []
        log = self.request_log

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                raw_input = body.get("input", [])
                texts = [raw_input] if isinstance(raw_input, str) else list(raw_input)
                log.append(texts)
                data = [{"index": i, "embedding": embed_text(text)} for i, text in enumerate(texts)]
                response_body = json.dumps({"data": data}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response_body)))
                self.end_headers()
                self.wfile.write(response_body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
