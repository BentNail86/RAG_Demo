# OSHA 1926 RAG Demo

A small, dependency-light **Retrieval-Augmented Generation (RAG)** pipeline that lets you
ask plain-English questions about OSHA's construction safety standards
(**29 CFR Part 1926**) and get answers grounded in the actual regulatory text, with
section citations.

Everything runs locally: the regulations are scraped from the public eCFR API, embedded
with a local embedding model served by [Ollama](https://ollama.com/), and queried against
a local chat model. No cloud API keys required. The retrieval math is kept as plain
NumPy + JSON so it stays easy to read and inspect.

## How it works

The pipeline is three scripts, run in order:

| Step | Script | What it does | Output |
|------|--------|--------------|--------|
| 1. Scrape | `scrape_osha.py` | Fetches Title 29, Part 1926 from the eCFR API as XML and parses each section (`§1926.xxx`) into a heading + body | `sections.jsonl` |
| 2. Index | `build_index.py` | Splits each section on CFR paragraph boundaries (`cfr_paragraphs.py`), groups them into ~350-word chunks, and embeds each with `nomic-embed-text` | `embeddings.npy`, `chunks.json` |
| 3. Ask | `ask.py` | Embeds your question, retrieves the top-k most similar chunks by cosine similarity, asks a local chat model to answer *only* from those excerpts, then verifies every citation (`citations.py`) | answer printed to console + `memory/` |

**Data files** (already included in this repo, so you can skip straight to step 3):

- `sections.jsonl` — one JSON record per regulation section (`section`, `title`, `text`)
- `embeddings.npy` — float32 matrix, one L2-normalized row per chunk
- `chunks.json` — chunk text + metadata, row-aligned with `embeddings.npy`. Each chunk
  carries `covers`: the exact paragraph citations it contains, e.g.
  `["1926.501(b)(1)", "1926.501(b)(2)"]`

## Citation verification

Chunks are cut on paragraph boundaries, never mid-paragraph, and every paragraph is
labeled with its full path (`[1926.501(b)(1)]`) inside the chunk text. The model is
told to copy those labels verbatim rather than assemble citations from markers in the
prose — the old sliding window used to orphan a `(b)(1)` marker into the previous
chunk, so the model would read the right rule and cite whatever marker was still
visible.

After each answer, `citations.py` grades every citation against the retrieved chunks:

| Verdict | Meaning |
|---------|---------|
| `OK` | cited path was retrieved, or is a parent of something retrieved |
| `?` | deeper than any retrieved path, but the marker appears in the text |
| `BAD` | never retrieved — the citation is wrong |

A `BAD` citation triggers one automatic retry that names the offending cites back to
the model. Verdicts are stored with each memory, so a bad citation can't be recalled
later and laundered into a fresh answer.

## Long-term memory

`ask.py` remembers past conversations: it's RAG pointed at itself. After each turn the
question and answer are embedded as a single Q&A pair and appended to a **second corpus**
under `memory/`. Later questions retrieve relevant past exchanges alongside the
regulations, so the bot recalls things you asked in earlier sessions.

- `memory/memories.jsonl` — one `{"question", "answer"}` record per turn
- `memory/memories.npy` — embedding matrix, row-aligned with the jsonl

These are created automatically on the first question; no setup needed. The two corpora
are kept **strictly separate in the prompt**: regulation excerpts are labeled
*authoritative*, while recalled turns are labeled *context only, unverified, may contain
errors*, and the system prompt tells the model that regulations always win on any
conflict. This provenance split is what prevents the model from treating its own past
mistakes as fact (retrieval-augmented error reinforcement).

Short-term memory (the recent-turn window) plus this long-term recall is how assistants
with persistent memory work under the hood.

## Prerequisites

- **Python 3** with `requests` and `numpy`:
  ```bash
  pip install requests numpy
  ```
- **[Ollama](https://ollama.com/)** running locally (defaults to `http://localhost:11434`) with the two models pulled:
  ```bash
  ollama pull nomic-embed-text          # embedding model (steps 2 & 3)
  ollama pull qwen2.5-coder:7b          # chat model (step 3)
  ```
  > The chat model is set in `ask.py` via `CHAT_MODEL`. Change it to whatever
  > `ollama list` shows if you prefer a different model.

## Usage

Because the index is already built and committed, you can jump straight to asking questions.

### Ask a question

```bash
# One-shot
python ask.py "What fall protection is required at 6 feet?"

# Interactive loop (Ctrl+C to quit)
python ask.py
```

Each answer prints the retrieved regulation chunks (with similarity scores and section
numbers), any recalled past turns, then the model's grounded response. The model is
instructed to answer only from the retrieved excerpts, cite section numbers like
`(1926.501(b)(1))`, and say so when the answer isn't in the text. Every turn is saved to
`memory/` for future recall. *(This is a demo, not legal advice.)*

### Rebuild the index from scratch (optional)

Only needed if you want fresh data or to change the chunking:

```bash
python scrape_osha.py     # re-fetch the latest 29 CFR 1926 -> sections.jsonl
python build_index.py     # re-chunk + re-embed -> embeddings.npy, chunks.json
```

## Configuration knobs

- `scrape_osha.py` — `TITLE` (29) and `PART` (1926) select which regulations to fetch.
- `build_index.py` — `CHUNK_WORDS` (350) caps chunk size; `OVERLAP_WORDS` (60) applies only to paragraphs too long to fit in one chunk; `EMBED_MODEL` sets the embedding model.
- `ask.py` — `TOP_K` (5) regulation chunks and `MEM_K` (2) past turns to retrieve; `EMBED_MODEL` / `CHAT_MODEL` / `OLLAMA_URL` configure the models and server.

## Notes

- The scraper uses `xml.etree.ElementTree` (standard library) because the eCFR API returns
  well-formed, structured XML meant for machines rather than human-facing HTML.
- Similarity search is a single matrix–vector product: because every embedding row is a
  unit vector, cosine similarity reduces to a dot product (`matrix @ query_vector`).
