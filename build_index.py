"""
Step 2: Chunk the sections and embed each chunk with a local embedding model
served by Ollama. Stores the index as plain numpy + JSON so the retrieval
math stays visible.

Chunks follow paragraph boundaries, not a blind word window. The old sliding
window would cut mid-paragraph, orphaning the "(b)(1)" marker into the previous
chunk -- so the model would read the right requirement, see a stray "(2)"
nearby, and cite that. Every chunk now carries the citations it actually
contains, as data, in `covers`.

Prereq:
    ollama pull nomic-embed-text

Usage:
    python build_index.py

Output:
    embeddings.npy   (float32 matrix, one row per chunk, L2-normalized)
    chunks.json      (chunk text + metadata, row-aligned with embeddings.npy)
"""

import json

import numpy as np
import requests

from cfr_paragraphs import split_paragraphs

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"

# Chunking knobs. Words, not tokens, to keep it dependency free.
# ~350 words is roughly 450-500 tokens for regulatory English.
CHUNK_WORDS = 350
OVERLAP_WORDS = 60


def split_long_paragraph(body: str, size: int, overlap: int):
    """Sliding window, used only for paragraphs too big to chunk whole.

    Cutting here is safe in a way the old whole-section version was not: every
    piece inherits the citation of the paragraph it came from, so the label
    survives the cut.
    """
    words = body.split()
    if len(words) <= size:
        yield body
        return
    step = size - overlap
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if len(piece) < overlap and start > 0:
            break
        yield " ".join(piece)


def build_chunks(section: str, title: str, text: str):
    """Group whole paragraphs up to the word budget, tracking what each covers."""
    chunks = []
    buffer = []          # list of (citation, body)
    buffer_words = 0

    def flush():
        nonlocal buffer, buffer_words
        if not buffer:
            return
        covers = list(dict.fromkeys(c for c, _ in buffer))
        # Label every paragraph, not just the first. A chunk can span a dozen of
        # them, and an unlabeled paragraph is exactly where the model starts
        # guessing which subsection it is reading.
        body = "\n".join(f"[{c}] {b}" for c, b in buffer)
        chunks.append({
            "section": section,
            "title": title,
            "citation": covers[0],
            "covers": covers,
            "text": f"{title}\n{body}",
        })
        buffer = []
        buffer_words = 0

    for citation, body in split_paragraphs(section, text):
        words = len(body.split())

        if words > CHUNK_WORDS:
            flush()
            for piece in split_long_paragraph(body, CHUNK_WORDS, OVERLAP_WORDS):
                chunks.append({
                    "section": section,
                    "title": title,
                    "citation": citation,
                    "covers": [citation],
                    "text": f"{title}\n[{citation}]\n{piece}",
                })
            continue

        if buffer_words + words > CHUNK_WORDS:
            flush()
        buffer.append((citation, body))
        buffer_words += words

    flush()
    return chunks


def embed(text: str) -> np.ndarray:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    resp.raise_for_status()
    return np.array(resp.json()["embedding"], dtype=np.float32)


def main():
    chunks = []
    with open("sections.jsonl", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for chunk in build_chunks(rec["section"], rec["title"], rec["text"]):
                chunk["chunk_id"] = len(chunks)
                chunks.append(chunk)

    print(f"Embedding {len(chunks)} chunks with {EMBED_MODEL}...")
    vectors = []
    for n, chunk in enumerate(chunks, 1):
        vectors.append(embed(chunk["text"]))
        if n % 50 == 0 or n == len(chunks):
            print(f"  {n}/{len(chunks)}")

    matrix = np.vstack(vectors)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)

    np.save("embeddings.npy", matrix)
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    print(f"Saved {matrix.shape[0]} x {matrix.shape[1]} embedding matrix.")


if __name__ == "__main__":
    main()
