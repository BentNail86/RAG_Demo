"""
Step 3: Ask questions. Embeds your question, retrieves the top-k chunks by
cosine similarity, and hands them to Qwen through Ollama for a grounded answer.

Now with long-term memory: every Q&A pair is embedded and appended to a second
corpus under memory/. Later questions retrieve relevant past exchanges alongside
the regulations. The two corpora are kept strictly separate in the prompt --
regulations are authoritative, memory is context-only and may contain errors.

Usage:
    python ask.py "What fall protection is required at 6 feet?"
    python ask.py            (interactive loop)
"""

import json
import os
import sys

import numpy as np
import requests

import citations

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5-coder:7b"   # change to whatever `ollama list` shows for your Qwen
TOP_K = 5           # regulation chunks to retrieve
MEM_K = 2           # older turns to recall by similarity

# Memory is retrieved two different ways because it serves two different jobs,
# and one mechanism was doing both badly. Measured against the stored turns:
#
#   ECHO exact       0.823      the same question, asked again
#   ECHO paraphrase  0.684      \
#   FOLLOW-UP        0.679       > no threshold separates these
#   NOVEL            0.633      /
#
# Similarity only cleanly identifies a near-verbatim repeat -- exactly the case
# where replaying the old answer is harmful, since the model then reproduces it
# instead of re-deriving it. Meanwhile "do those machines need seat belts?"
# retrieved the harness turn, not the earthmoving turn it plainly refers to: a
# pronoun-heavy follow-up carries too little content to embed, so its antecedent
# is chosen at random. The antecedent of "those" is a fact about conversation
# ORDER, not about geometry, so recency supplies it and similarity does not.
RECENT_TURNS = 2    # always included, by position -- this is what resolves "those"
MEM_FLOOR = 0.70    # below this, similarity recall is noise (novel Qs peaked 0.63)
MEM_ECHO = 0.80     # at or above, treat as the same question re-asked

# A retrieval-confidence floor, measured as the score spread across the top-k.
# On "what safety precautions ... around heavy equipment?" the top 5 spanned
# 0.700..0.692 and the correct subpart sat at rank 28 with 0.660 -- 40
# thousandths covering 28 chunks. When the band is that flat the ordering
# inside it is noise, and the top 5 are the top 5 by accident. On a question
# the corpus can actually answer ("operating earthmoving equipment like loaders
# and dozers") the same 5 spanned 0.731..0.639. The spread is a usable signal
# for "this question has no direction", and it costs one subtraction.
SPREAD_FLOOR = 0.05

# Retrieve wide with the cheap dot product, then let a model that reads the
# question and the excerpt together pick the final TOP_K. 30, not 20: the
# earthmoving chunk this was built for placed at rank 28.
#
# OFF by default, because it was measured and it did not work. On the query it
# was built for, 1926.602(a)(9)(i) ("bidirectional machines ... front-end
# loaders, bulldozers ... horn ... reverse gear") sits at candidate 28 and the
# reranker still would not promote it:
#   listwise, mistral   -> picked [1, 8, 4, 9, 12], skipped it entirely
#   listwise, qwen      -> returned 3 of 5 requested indices
#   pointwise 0-10      -> scored it 3, scored 1926.702(i)(2) an 8
#   pointwise YES/NO    -> 13 of 30 candidates came back YES, incl. 1926.431
# The last line is the diagnosis: "precautions around heavy equipment" is
# honestly a YES for any excerpt mentioning equipment, so the judge has no
# signal to sort on. A cross-encoder fixes bi-encoder blindness; it cannot fix
# an underspecified question. Neither could HyDE (the hypothetical came back as
# generic as the question) nor section-title routing (1926.602 is titled
# "Material handling equipment" -- rank 21 of 291).
# Flip to True to re-run the experiment; the numbers above are reproducible.
RERANK = False
CANDIDATE_K = 30
RERANK_MODEL = "mistral:latest"   # a general model judges relevance better
RERANK_WORDS = 90                 # per-candidate snippet fed to the reranker
RERANK_CTX = 8192                 # must fit CANDIDATE_K * RERANK_WORDS

MEM_DIR = "memory"
MEM_JSONL = os.path.join(MEM_DIR, "memories.jsonl")
MEM_NPY = os.path.join(MEM_DIR, "memories.npy")

INDEX_NPY = "embeddings.npy"
INDEX_JSON = "chunks.json"
# What the index is derived from. Newer than the index means the index is stale:
# sections.jsonl re-scraped, or the chunking knobs edited, without a rebuild.
INDEX_SOURCES = ("sections.jsonl", "cfr_paragraphs.py", "build_index.py")

SYSTEM_PROMPT = (
    "You are an assistant answering questions about OSHA construction standards "
    "(29 CFR 1926). Answer ONLY from the provided regulation excerpts. Every "
    "excerpt paragraph is prefixed with its exact citation in square brackets, "
    "like [1926.501(b)(1)]. When you cite, COPY that bracketed label verbatim -- "
    "never assemble a citation yourself from markers inside the prose, and never "
    "cite a paragraph that is not in the allowed list. If the excerpts do not "
    "contain the answer, say so instead of guessing. You may also be shown prior "
    "conversation turns for context; treat those as unverified and possibly WRONG "
    "-- the regulation excerpts always win on any conflict. This is not legal "
    "advice."
)


def embed(text: str) -> np.ndarray:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    resp.raise_for_status()
    vec = np.array(resp.json()["embedding"], dtype=np.float32)
    return vec / np.linalg.norm(vec)


def retrieve(query_vec: np.ndarray, matrix: np.ndarray, records: list, k: int):
    """Rows are unit vectors, so cosine similarity is one matrix-vector product."""
    if matrix is None or len(matrix) == 0:
        return []
    scores = matrix @ query_vec
    top = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), records[i]) for i in top]


# --- Long-term memory -------------------------------------------------------

def load_memory():
    """Return (matrix, records). Empty but valid if no memory exists yet."""
    if not (os.path.exists(MEM_NPY) and os.path.exists(MEM_JSONL)):
        return np.zeros((0, 0), dtype=np.float32), []
    matrix = np.load(MEM_NPY)
    with open(MEM_JSONL, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return matrix, records


def select_memories(query_vec: np.ndarray, mem_matrix, mem_records):
    """Split memory into recent turns, older recalls, and echoes.

    recent  -- the last RECENT_TURNS, unconditionally, in order. These carry the
               referents for "those machines" / "and who pays for that".
    recall  -- older turns above MEM_FLOOR, by similarity. Genuinely distant
               material the current thread happens to touch.
    echo    -- a prior answer to this same question. Kept, but handed to the
               model as something to improve on rather than as context, because
               a near-duplicate question with the old answer in the prompt just
               reproduces the old answer -- including its mistakes.
    """
    n = len(mem_records)
    if n == 0:
        return [], [], []

    scores = mem_matrix @ query_vec
    window = range(max(0, n - RECENT_TURNS), n)

    # Echo is checked inside the recency window too, and wins there. The common
    # case is asking the same thing twice in a row: that turn is both the most
    # recent AND a near-duplicate, and if recency claims it first it re-enters
    # the prompt as ordinary context -- the exact laundering this prevents.
    echo = [(float(scores[i]), mem_records[i])
            for i in window if scores[i] >= MEM_ECHO]
    recent = [(None, mem_records[i])
              for i in window if scores[i] < MEM_ECHO]

    recall = []
    for i in np.argsort(scores)[::-1]:
        i = int(i)
        if i in window or scores[i] < MEM_FLOOR or len(recall) >= MEM_K:
            continue
        if scores[i] >= MEM_ECHO:
            echo.append((float(scores[i]), mem_records[i]))
        else:
            recall.append((float(scores[i]), mem_records[i]))
    return recent, recall, echo


def save_memory(query: str, answer_text: str, vector: np.ndarray, verdicts=None):
    """Append one memory to BOTH files together to preserve row alignment.

    The unit of memory is the Q&A pair, not a lone message -- a context-free
    answer embeds as mush. Keep the two appends adjacent so a crash can't leave
    the matrix and the jsonl out of sync (the misery-bug from build_index).
    """
    os.makedirs(MEM_DIR, exist_ok=True)
    row = vector.reshape(1, -1)

    if os.path.exists(MEM_NPY):
        matrix = np.load(MEM_NPY)
        matrix = np.vstack([matrix, row]) if matrix.size else row
    else:
        matrix = row
    np.save(MEM_NPY, matrix)

    record = {"question": query, "answer": answer_text}
    if verdicts:
        record["citations"] = verdicts
        record["citations_clean"] = all(v == "ok" for v in verdicts.values())
    with open(MEM_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def memory_embedding_text(query: str, answer_text: str) -> str:
    """Embed the pairing so it lands near future related questions."""
    return f"Q: {query}\nA: {answer_text}"


# --- Reranking --------------------------------------------------------------

RERANK_PROMPT = (
    "You rank regulation excerpts by how well they answer a question about "
    "construction safety. Judge the SUBSTANCE of each excerpt against the "
    "question -- an excerpt that merely shares vocabulary with the question "
    "(equipment, protective, hazard) but regulates a different activity is a "
    "BAD match. Reply with ONLY a JSON array of the excerpt numbers, best "
    "first, no prose. Example: [12, 3, 27, 1, 9]"
)


def rerank(query: str, hits: list, k: int) -> list:
    """Re-score candidates with a model that reads query and chunk TOGETHER.

    nomic is a bi-encoder: the question and the excerpt are embedded in mutual
    ignorance and compared afterward, which is why a question phrased in
    generic safety vocabulary lands on whichever subpart is densest in that
    vocabulary. Here both halves sit in one context window, so "precautions
    around heavy equipment" can be judged against what the excerpt actually
    regulates rather than against which words it happens to contain.

    Any failure -- bad JSON, dead server, garbage indices -- falls back to the
    embedding order, so reranking can only reorder, never lose the answer.
    """
    if len(hits) <= k:
        return hits[:k]

    listing = "\n\n".join(
        f"[{n}] {c['covers'][0]} -- {' '.join(c['text'].split()[:RERANK_WORDS])}"
        for n, (_, c) in enumerate(hits)
    )
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": RERANK_MODEL,
                "stream": False,
                # Ollama defaults to a 2048-token window, which would silently
                # truncate the candidate list and quietly rank a subset.
                "options": {"num_ctx": RERANK_CTX, "temperature": 0},
                "messages": [
                    {"role": "system", "content": RERANK_PROMPT},
                    {"role": "user",
                     "content": f"Question: {query}\n\nExcerpts:\n\n{listing}"},
                ],
            },
            timeout=300,
        )
        resp.raise_for_status()
        raw = resp.json()["message"]["content"]
        start, end = raw.find("["), raw.rfind("]")
        order = json.loads(raw[start:end + 1]) if start != -1 < end else []
    except (requests.RequestException, ValueError, KeyError) as exc:
        print(f"  [rerank unavailable: {exc}; keeping embedding order]")
        return hits[:k]

    seen, picked = set(), []
    for n in order:
        if isinstance(n, int) and 0 <= n < len(hits) and n not in seen:
            seen.add(n)
            picked.append(hits[n])
    # Backfill from embedding order if the model returned too few.
    picked += [h for i, h in enumerate(hits) if i not in seen]
    return picked[:k]


# --- Retrieval diagnostic ---------------------------------------------------

def why(query: str, prefix: str, matrix, chunks, k: int = TOP_K):
    """Where did the section you EXPECTED place in the ranking it lost?

    The citation check validates provenance -- did the model cite what it read.
    Nothing in it can notice that retrieval handed over the wrong subpart in the
    first place, because it only ever sees the chunks retrieval delivered. This
    is the other half: score a section you believe is relevant against the
    ranking, and read off which failure you have.

        near miss  (rank ~6-30)  -> k is too small; widen it, or rerank
        far miss   (rank 100+)   -> query and section point different
                                    directions; rephrase or add keyword search
    """
    query_vec = embed(query)
    scores = matrix @ query_vec
    order = np.argsort(scores)[::-1]
    rank_of = {int(idx): r for r, idx in enumerate(order)}

    hits = [i for i, c in enumerate(chunks) if c["section"].startswith(prefix)]
    if not hits:
        print(f"  no chunks in the corpus match section prefix {prefix!r}")
        return

    print(f"\n  query:  {query}")
    print(f"  winner: rank 0 scored {scores[order[0]]:.3f}, "
          f"top-{k} cutoff was {scores[order[k - 1]]:.3f}")
    print(f"  {prefix} has {len(hits)} chunk(s):")
    for i in sorted(hits, key=lambda i: rank_of[i])[:10]:
        span = chunks[i]["covers"][0]
        print(f"    rank {rank_of[i]:<6} {scores[i]:.3f}  {span}")

    best = min(hits, key=lambda i: rank_of[i])
    gap = scores[order[k - 1]] - scores[best]
    print(f"  -> best placement rank {rank_of[best]} of {len(chunks)}, "
          f"{gap:+.3f} vs the cutoff")


# --- Prompting --------------------------------------------------------------

def format_turns(hits) -> str:
    return "\n\n---\n\n".join(
        f"Q: {c['question']}\nA: {c['answer']}"
        + ("" if c.get("citations_clean", True)
           else "\n(NOTE: citations in this past answer failed verification "
                "-- do not reuse them.)")
        for _, c in hits
    )


def answer(query: str, reg_hits, recent, recall, echo, correction: str = "") -> str:
    reg_context = "\n\n---\n\n".join(c["text"] for _, c in reg_hits)
    allowed = citations.allowed_citations([c for _, c in reg_hits])
    blocks = [
        f"Regulation excerpts from 29 CFR 1926 (AUTHORITATIVE):\n\n{reg_context}",
        "The ONLY citations you may use:\n" + "\n".join(allowed),
    ]

    if recent:
        blocks.append(
            "Immediately preceding conversation, oldest first. Use this ONLY to "
            "resolve what the question refers to -- pronouns like \"those\", "
            "\"that equipment\", or an elliptical follow-up. It is unverified "
            f"and may contain errors:\n\n{format_turns(recent)}"
        )

    if recall:
        blocks.append(
            "Older related turns (CONTEXT ONLY -- unverified, may contain "
            f"errors):\n\n{format_turns(recall)}"
        )

    if echo:
        # Handing this back as ordinary context is how a wrong answer becomes
        # permanent: the question is nearly identical, so the old answer is the
        # single most on-topic text in the prompt and gets copied forward.
        blocks.append(
            "You have been asked this question before. Your previous answer is "
            "shown below ONLY so you can do better. Do NOT copy it or treat it "
            "as correct -- re-derive your answer from the regulation excerpts "
            "above, and if the excerpts do not support something the previous "
            f"answer claimed, leave it out:\n\n{format_turns(echo)}"
        )

    user_msg = "\n\n====\n\n".join(blocks) + f"\n\nQuestion: {query}"
    if correction:
        user_msg += f"\n\n{correction}"

    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def run(query: str, matrix, chunks, mem_matrix, mem_records):
    query_vec = embed(query)
    candidates = retrieve(query_vec, matrix, chunks, CANDIDATE_K)
    recent, recall, echo = select_memories(query_vec, mem_matrix, mem_records)

    # The spread that flags a directionless question is a property of the
    # embedding geometry, so measure it before the reranker rewrites the order.
    spread = (candidates[0][0] - candidates[TOP_K - 1][0]) if candidates else 0.0

    reg_hits = (rerank(query, candidates, TOP_K) if RERANK
                else candidates[:TOP_K])
    embed_rank = {id(c): n for n, (_, c) in enumerate(candidates)}

    print("\nRetrieved regulations:")
    for score, c in reg_hits:
        span = c["covers"][0]
        if len(c["covers"]) > 1:
            span += f" .. {c['covers'][-1].split(c['section'])[-1]}"
        moved = embed_rank.get(id(c)) if RERANK else None
        print(f"  {score:.3f}  {span}"
              + (f"   (embed rank {moved})" if moved is not None else ""))

    if spread < SPREAD_FLOOR:
        print(f"  [!] low retrieval confidence: top-{TOP_K} spread only "
              f"{spread:.3f}. These chunks are barely separated from each "
              f"other or from rank {TOP_K + 1}+; the answer may be grounded in "
              "the wrong subpart. Try a more specific question, or run "
              "`why <section>` to check where you expected it to land.")
    for label, hits in (("Recent turns", recent), ("Recalled from memory", recall),
                        ("Previously asked (answer withheld as context)", echo)):
        if hits:
            print(f"{label}:")
            for score, c in hits:
                mark = "  -  " if score is None else f"{score:.3f}"
                print(f"  {mark}  {c['question'][:60]}")

    reg_chunks = [c for _, c in reg_hits]
    reply = answer(query, reg_hits, recent, recall, echo)
    verdicts = citations.audit(reply, reg_chunks)

    # One corrective pass. Handing back the specific bad citations works better
    # than a generic "try again" -- the model can see what it invented.
    bad = [c for c, v in verdicts.items() if v == "unsupported"]
    if bad:
        print(f"\n[citation check] retrying, unsupported: {', '.join(bad)}")
        correction = (
            "Your previous answer cited " + ", ".join(bad) + ", which do not "
            "appear in the excerpts above. Rewrite the answer using ONLY "
            "citations from the allowed list, copied exactly. If no allowed "
            "citation supports a claim, drop the claim."
        )
        reply = answer(query, reg_hits, recent, recall, echo, correction=correction)
        verdicts = citations.audit(reply, reg_chunks)

    print("\n" + reply + "\n")
    print("Citation check:")
    print(citations.format_report(verdicts))

    still_bad = [c for c, v in verdicts.items() if v == "unsupported"]
    if still_bad:
        print(f"  -> {len(still_bad)} citation(s) NOT supported by retrieved text.")

    # Persist this turn, then reflect it into the in-memory arrays so it's
    # retrievable within the same interactive session.
    # Memory is retrieved into future prompts, so an unchecked bad citation
    # would get recalled as context and laundered into a later answer. Record
    # the verdict alongside it.
    mem_vec = embed(memory_embedding_text(query, reply))
    save_memory(query, reply, mem_vec, verdicts)
    row = mem_vec.reshape(1, -1)
    mem_matrix = np.vstack([mem_matrix, row]) if mem_matrix.size else row
    mem_records.append({
        "question": query,
        "answer": reply,
        "citations": verdicts,
        "citations_clean": all(v == "ok" for v in verdicts.values()),
    })
    return mem_matrix, mem_records


def check_index(matrix, chunks) -> bool:
    """Warn when the loaded index no longer matches what produced it.

    Two failures, both otherwise silent, both indistinguishable from a working
    system until you read an answer closely:

    misaligned -- np.save and json.dump are separate writes, so an interrupted
                  build leaves row i describing a chunk that is no longer chunk
                  i. Retrieval still returns five confident hits; they are the
                  text of five different paragraphs than the ones scored. The
                  citation check cannot catch this, because it grades the answer
                  against the chunks retrieval handed over -- which are exactly
                  the wrong ones.
    stale      -- the index predates its inputs. Answers are grounded in the
                  previous scrape, or in the previous chunking.

    Warn, don't exit: a stale index still answers usefully, and the whole point
    of printing the reason is that the user can judge which case they are in.
    """
    ok = True

    if len(matrix) != len(chunks):
        ok = False
        print(f"  [!] INDEX MISALIGNED: {len(matrix)} embedding row(s) but "
              f"{len(chunks)} chunk(s). Row i no longer describes chunk i, so "
              f"retrieved text and scores belong to different paragraphs. "
              f"Re-run build_index.py before trusting anything below.")

    built = os.path.getmtime(INDEX_NPY)
    stale = [s for s in INDEX_SOURCES
             if os.path.exists(s) and os.path.getmtime(s) > built]
    if stale:
        ok = False
        print(f"  [!] {INDEX_NPY} is older than {', '.join(stale)}. "
              f"The index was built from an earlier version of "
              f"{'those' if len(stale) > 1 else 'that'}; re-run build_index.py.")

    if os.path.exists(INDEX_JSON):
        skew = abs(os.path.getmtime(INDEX_JSON) - built)
        if skew > 300 and ok:
            print(f"  [!] {INDEX_JSON} and {INDEX_NPY} were written "
                  f"{skew / 60:.0f} minutes apart. They are meant to be one "
                  f"write; one of them is probably from an older build.")
            ok = False

    return ok


def main():
    matrix = np.load(INDEX_NPY)
    with open(INDEX_JSON, encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunk(s).")
    check_index(matrix, chunks)

    mem_matrix, mem_records = load_memory()
    print(f"Loaded {len(mem_records)} remembered turn(s).")

    if len(sys.argv) > 1:
        run(" ".join(sys.argv[1:]), matrix, chunks, mem_matrix, mem_records)
        return

    print("OSHA 1926 RAG. Ctrl+C to quit.")
    print("  why <section> [| question]   where a section placed in the ranking")
    last_query = ""
    while True:
        query = input("\n> ").strip()
        if not query:
            continue

        if query.startswith("why "):
            arg = query[4:].strip()
            prefix, _, alt = arg.partition("|")
            probe = alt.strip() or last_query
            if not probe:
                print("  ask something first, or: why 1926.602 | your question")
                continue
            why(probe, prefix.strip(), matrix, chunks)
            continue

        last_query = query
        mem_matrix, mem_records = run(
            query, matrix, chunks, mem_matrix, mem_records
        )


if __name__ == "__main__":
    main()
