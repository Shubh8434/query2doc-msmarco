"""Query2Doc MS MARCO query-expansion package.

Modules (added in later phases):
  - prompt.py        verbatim Query2Doc prompt + reformulation
  - retrieval.py     Pyserini BM25 search + trec_eval wrappers
  - generate.py      pseudo-document generation (zero-shot / SFT / DPO checkpoints)
  - data.py          MS MARCO loading + disjoint train/DPO splits
  - train_sft.py     supervised fine-tuning
  - train_dpo.py     DPO with retrieval feedback
"""
