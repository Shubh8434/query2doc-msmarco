#!/usr/bin/env python3
"""src/prompt.py — Query2Doc prompt, reformulation, and topics writer (Phase 3).

This is the shared backbone used by all three configurations (zero-shot, SFT,
SFT+DPO). Everything here follows the assignment brief exactly:

  * PROMPT (verbatim, section 3):
        Write a passage that answers the given query:
        Query: {query_text}
        Passage:

  * Query2Doc reformulation (section 4 / Appendix A):
        reformulated_query = (original_query x 5) + LLM_generated_pseudo_passage

  * Topics file (Appendix A): one line per query, tab-separated
        <qid>\\t<reformulated_query>
"""
from __future__ import annotations

import re

# --- verbatim prompt (brief, section 3) -------------------------------------
# The three content lines between the triple-quote fences in the PDF. "{query}"
# is substituted per query; the model continues after "Passage:".
PROMPT_TEMPLATE = (
    "Write a passage that answers the given query:\n"
    "Query: {query_text}\n"
    "Passage:"
)


def build_prompt(query_text: str) -> str:
    """Render the verbatim Query2Doc prompt for one query."""
    return PROMPT_TEMPLATE.format(query_text=query_text)


# --- Query2Doc reformulation (brief, section 4 / Appendix A) ----------------
QUERY_REPEAT = 5  # the original query is repeated 5x to up-weight its terms


def _clean_field(text: str) -> str:
    """Collapse tabs/newlines so a reformulated query stays on ONE TSV line."""
    return re.sub(r"\s+", " ", text.replace("\t", " ").replace("\n", " ")).strip()


def reformulate(query_text: str, pseudo_passage: str) -> str:
    """Query2Doc expansion: (original_query x 5) + generated pseudo-passage.

    The 5x repetition up-weights the original query terms under BM25; the
    pseudo-passage contributes expansion terms. Result is a single TSV-safe line.
    """
    q = _clean_field(query_text)
    p = _clean_field(pseudo_passage)
    repeated = " ".join([q] * QUERY_REPEAT)
    return f"{repeated} {p}".strip()


def write_topics_tsv(path: str, rows: dict[str, str]) -> int:
    """Write a Pyserini topics file: <qid>\\t<reformulated_query> per line.

    `rows` maps qid -> reformulated_query. Returns the number of lines written.
    """
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for qid, reformulated in rows.items():
            # defensive: never let a stray tab/newline break the 2-column format
            line = _clean_field(reformulated)
            f.write(f"{qid}\t{line}\n")
            n += 1
    return n


if __name__ == "__main__":
    # tiny self-demonstration
    demo_q = "what is a passage index"
    demo_p = "A passage index maps terms to the passages that contain them."
    print("PROMPT:\n" + build_prompt(demo_q))
    print("\nREFORMULATED:\n" + reformulate(demo_q, demo_p))
