"""
Citation checking for generated answers.

Chunking fixed the common failure (model reads the right rule, cites the marker
that happened to be visible). This is the backstop for the rest: pull every
citation out of an answer and ask whether the retrieved text actually supports
it. Nothing here trusts the model -- it only compares strings against the
paragraph paths the index produced.

Verdicts:
    ok          cited path was retrieved, or is a parent of something retrieved
    unverified  deeper than any retrieved path, but the marker appears in the
                text (likely an inline subparagraph we did not split out)
    unsupported cited path was never retrieved -- treat the citation as wrong
"""

import re

CITE_RE = re.compile(r"\b(19\d{2}\.\d+[a-zA-Z]?)((?:\s*\([0-9a-zA-Z]{1,4}\))*)")
TOKEN_RE = re.compile(r"\(([0-9a-zA-Z]{1,4})\)")


def parse(citation: str):
    """'1926.501(b)(1)' -> ('1926.501', ['b', '1']). None if it isn't one."""
    match = CITE_RE.match(citation.strip().lstrip("§ ").strip())
    if not match:
        return None
    return match.group(1), TOKEN_RE.findall(match.group(2) or "")


def extract(text: str):
    """Every distinct citation in the answer, in order of first appearance."""
    found = []
    for match in CITE_RE.finditer(text):
        section = match.group(1)
        tokens = TOKEN_RE.findall(match.group(2) or "")
        normalized = section + "".join(f"({t})" for t in tokens)
        if normalized not in found:
            found.append(normalized)
    return found


def is_prefix(shorter, longer) -> bool:
    """Path-aware prefix test, so (b)(1) never matches against (b)(11)."""
    sec_a, tok_a = shorter
    sec_b, tok_b = longer
    return sec_a == sec_b and tok_b[:len(tok_a)] == tok_a


def check(citation: str, chunks) -> str:
    """Grade one citation against the retrieved chunks."""
    cited = parse(citation)
    if cited is None:
        return "unsupported"

    covered = [(c, parse(c)) for chunk in chunks for c in chunk["covers"]]
    covered = [(raw, p) for raw, p in covered if p]

    for raw, path in covered:
        # Exact hit, or the model cited a parent of what we retrieved. Citing
        # 1926.501(b) when (b)(1) was retrieved is correct, just less specific.
        if path == cited or is_prefix(cited, path):
            return "ok"

    # Deeper than anything we indexed. Legitimate when the subparagraph was
    # inline in its parent's line -- so require the marker to literally appear
    # in the parent's text before letting it pass as merely unverified.
    for raw, path in covered:
        if is_prefix(path, cited):
            extra = cited[1][len(path[1]):]
            body = paragraph_body(chunks, raw)
            if body and all(f"({t})" in body for t in extra):
                return "unverified"

    return "unsupported"


def paragraph_body(chunks, citation: str) -> str:
    """The text of one labeled paragraph, as written into the chunk."""
    for chunk in chunks:
        if citation not in chunk["covers"]:
            continue
        for line in chunk["text"].split("\n"):
            if line.startswith(f"[{citation}] "):
                return line
    return ""


def audit(answer_text: str, chunks):
    """Return {citation: verdict} for every citation in the answer."""
    return {c: check(c, chunks) for c in extract(answer_text)}


def allowed_citations(chunks):
    """Flat list of every path the retrieved chunks can support."""
    out = []
    for chunk in chunks:
        for c in chunk["covers"]:
            if c not in out:
                out.append(c)
    return out


def format_report(verdicts: dict) -> str:
    if not verdicts:
        return "  (no citations in answer)"
    symbol = {"ok": "OK  ", "unverified": "?   ", "unsupported": "BAD "}
    return "\n".join(
        f"  {symbol[v]} {c}" for c, v in verdicts.items()
    )
