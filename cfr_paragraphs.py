"""
Paragraph-path parsing for 29 CFR text.

The point of this module is to turn a wall of regulation text into blocks that
each know their own citation, so a chunk can say "I am 1926.501(b)(1)" instead
of making the language model guess from whatever markers happen to survive the
chunk boundary.

CFR nests its paragraphs as (a) -> (1) -> (i) -> (A), and then repeats the
cycle for the rare deep ones. Level is therefore inferrable from the shape of
the marker -- with one genuine ambiguity: (i), (v) and (x) are both lowercase
letters and roman numerals. We resolve those by asking which reading continues
the sequence we are already in. After (h), an (i) is a letter. After (b)(1), an
(i) opens a roman level.
"""

import re

# Leading markers only. A line like "(2) Leading edges. (i) Each employee..."
# yields the path for (2); the inline (i) stays in the body text. Coarser, but
# a coarse citation is still a true one -- and truth is the whole point here.
MARKER_RE = re.compile(r"^((?:\([0-9a-zA-Z]{1,4}\))+)")
SINGLE_RE = re.compile(r"\(([0-9a-zA-Z]{1,4})\)")

ROMAN_RE = re.compile(r"^[ivxlcdm]+$")
ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}

# Level in the CFR cycle for each marker shape. Index is the depth at which a
# marker of that type is expected to appear.
CYCLE = ["lower", "digit", "roman", "upper", "digit", "roman"]


def roman_to_int(token: str) -> int:
    total = 0
    prev = 0
    for ch in reversed(token):
        value = ROMAN_VALUES[ch]
        total += -value if value < prev else value
        prev = max(prev, value)
    return total


def int_to_roman(n: int) -> str:
    pairs = [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"),
             (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"),
             (5, "v"), (4, "iv"), (1, "i")]
    out = []
    for value, sym in pairs:
        while n >= value:
            out.append(sym)
            n -= value
    return "".join(out)


def token_types(token: str):
    """Every reading this token could plausibly be. Usually one; (i) gives two."""
    types = []
    if token.isdigit():
        types.append("digit")
    if len(token) == 1 and token.isalpha() and token.islower():
        types.append("lower")
    if token.isalpha() and token.islower() and ROMAN_RE.match(token):
        types.append("roman")
    if token.isalpha() and token.isupper():
        types.append("upper")
    return types


def first_of(kind: str) -> str:
    return {"lower": "a", "digit": "1", "roman": "i", "upper": "A"}[kind]


def successor(kind: str, token: str) -> str:
    if kind == "digit":
        return str(int(token) + 1)
    if kind == "roman":
        return int_to_roman(roman_to_int(token) + 1)
    if kind == "lower":
        return chr(ord(token) + 1)
    if kind == "upper":
        return chr(ord(token) + 1)
    raise ValueError(kind)


def levels_for(kind: str):
    """Depths in the cycle where this marker shape belongs, shallowest first."""
    return [i for i, k in enumerate(CYCLE) if k == kind]


def place(stack: list, token: str) -> list:
    """Return the new path stack after seeing `token`.

    Scoring picks the reading that best fits where we already are: continuing an
    open sequence beats opening a fresh level, which beats restarting one.
    """
    best_score = -1
    best_level = None

    for kind in token_types(token):
        for level in levels_for(kind):
            if level < len(stack):
                current = stack[level]
                # Only compare within the same shape -- successor("lower", "1")
                # is nonsense and would crash.
                same_shape = kind in token_types(current)
                if same_shape and token == successor(kind, current):
                    score = 3
                elif len(stack) == level and token == first_of(kind):
                    score = 2
                else:
                    score = 1
            elif len(stack) == level:
                # Opening a level. Often the level's first marker was inline on
                # the parent's line ("(a) General. (1) This section..."), so the
                # first one we see at line start is (2) -- still a real level.
                score = 2 if token == first_of(kind) else 1
            else:
                score = 0

            if score > best_score:
                best_score = score
                best_level = level

    if best_level is None or best_score == 0:
        # Unrecognizable marker: treat it as a continuation of the current path
        # rather than inventing a level for it.
        return stack

    return stack[:best_level] + [token]


INLINE_RE = re.compile(r"\(([0-9a-zA-Z]{1,4})\)")
# A cross-reference, not a paragraph break: "...set forth in § 1926.502(b)(1)".
XREF_RE = re.compile(r"(?:§|19\d{2}\.\d+[a-zA-Z]?)(?:\s*\([0-9a-zA-Z]{1,4}\))*\s*$")


def split_inline_first_child(stack: list, line: str):
    """Split "(a) Training program. (1) The employer shall..." into two blocks.

    CFR routinely runs a level's first child inline with its parent's heading.
    Left alone, that child's text gets filed under the parent, and a model that
    correctly cites (a)(1) gets flagged for citing something we never labeled.
    Only the *first* child of the next level qualifies, which keeps us away from
    the inline cross-references that litter this text.
    """
    expected_level = len(stack)
    if expected_level >= len(CYCLE):
        return None
    expected = first_of(CYCLE[expected_level])

    for match in INLINE_RE.finditer(line):
        if match.start() == 0:
            continue
        if match.group(1) != expected:
            continue
        if XREF_RE.search(line[:match.start()]):
            continue
        head = line[:match.start()].strip()
        tail = line[match.start():].strip()
        if not head or not tail:
            return None
        return head, tail, expected
    return None


def split_paragraphs(section: str, text: str):
    """Yield (citation, body) for each paragraph, in document order.

    Lines with no marker -- continuation prose, table rows, appendix material --
    attach to whatever path is currently open.
    """
    stack = []
    out = []

    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue

        match = MARKER_RE.match(line)
        if match:
            for token in SINGLE_RE.findall(match.group(1)):
                stack = place(stack, token)
            citation = section + "".join(f"({t})" for t in stack)

            inline = split_inline_first_child(stack, line)
            if inline:
                head, tail, token = inline
                out.append([citation, head])
                stack = stack + [token]
                out.append([section + "".join(f"({t})" for t in stack), tail])
            else:
                out.append([citation, line])
        elif out:
            out[-1][1] += " " + line
        else:
            out.append([section, line])

    return [(c, b) for c, b in out]
