"""Build the word list from UncheatableEval-2026-07, replacing the
provenance-less German list.

    uv run python scripts/build_wordlist.py

Source: huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-07 (an
anti-contamination LLM-eval corpus: freshly published human text as of its
collection date, not model output). We take five of its fifteen categories --
wikipedia_english, bbc_news, ao3_english, wikipedia_nonenglish, ao3_nonenglish
-- and drop the rest (arxiv/biorxiv/github: math and code, explicitly out of
scope). The two "nonenglish" categories are further filtered by their
`metadata.language` field to a Germanic + Romance mix; English is kept
unfiltered as the Germanic anchor.

Words are extracted from `untruncated_content` (the full article/fic, not the
eval-budget-truncated `content` field) with natural repetition preserved: a
word occurring 50 times in the corpus appears 50 times in the output list.
This is a corpus-frequency word list, not a deduplicated dictionary -- see
README, Data.

Alongside it, `data/words.lang.txt` records the source document's language for
each occurrence, one code per line, aligned with `words.txt`. That label is the
first external context the chain is conditioned on: it is a genuine property of
where the word came from rather than something derivable from its own bytes.
"""
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).parent
PARQUET = HERE / ".." / "data" / "uncheatable_2026-07.parquet"
OUT_WORDS = HERE / ".." / "data" / "words.txt"
OUT_LANGS = HERE / ".." / "data" / "words.lang.txt"
OUT_PROVENANCE = HERE / ".." / "data" / "PROVENANCE.json"
MAX_BYTES = 10

SOURCE_URL = "https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-07"

CATEGORIES = [
    "wikipedia_english", "bbc_news", "ao3_english",
    "wikipedia_nonenglish", "ao3_nonenglish",
]

# metadata.language values (both English names and native display names show
# up across the two nonenglish categories) -> canonical code. English is
# handled separately (kept whole, not filtered) since it's one of the five
# categories directly.
LANGUAGE_MAP = {
    "german": "de", "deutsch": "de",
    "dutch": "nl",
    "swedish": "sv",
    "french": "fr", "français": "fr",
    "spanish": "es", "español": "es",
    "portuguese": "pt", "português brasileiro": "pt",
    "italian": "it", "italiano": "it",
}

WORD_RE = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
    words = WORD_RE.findall(text)
    return [w for w in words if len(w.encode("utf-8")) <= MAX_BYTES]


def load_rows():
    table = pq.read_table(PARQUET)
    mask = None
    for cat in CATEGORIES:
        m = pc.equal(table.column("category"), cat)
        mask = m if mask is None else pc.or_(mask, m)
    sub = table.filter(mask)
    cats = sub.column("category").to_pylist()
    texts = sub.column("untruncated_content").to_pylist()
    metas = sub.column("metadata").to_pylist()

    rows = []
    dropped_lang = Counter()
    kept_lang = Counter()
    for cat, text, meta in zip(cats, texts, metas):
        code = "en"
        if cat in ("wikipedia_nonenglish", "ao3_nonenglish"):
            lang_raw = json.loads(meta).get("language", "")
            code = LANGUAGE_MAP.get(lang_raw.strip().lower())
            if code is None:
                dropped_lang[lang_raw] += 1
                continue
        kept_lang[f"{cat}:{code}"] += 1
        rows.append((text, code))
    return rows, dropped_lang, kept_lang


def main():
    if not PARQUET.exists():
        sys.exit(f"missing {PARQUET} -- download it first "
                 "(see scripts/build_wordlist.py docstring)")

    rows, dropped_lang, kept_lang = load_rows()
    print(f"{len(rows)} documents after category + language filtering")

    texts = [text for text, _ in rows]
    codes = [code for _, code in rows]
    with mp.Pool(os.cpu_count()) as pool:
        chunks = pool.map(tokenize, texts, chunksize=8)
    words = [w for chunk in chunks for w in chunk]
    langs = [code for code, chunk in zip(codes, chunks) for _ in chunk]

    print(f"{len(words)} word occurrences (<= {MAX_BYTES} bytes) extracted")
    print("occurrences per language: "
          + ", ".join(f"{k}={v}" for k, v in sorted(Counter(langs).items())))

    OUT_WORDS.write_text("\n".join(words) + "\n", encoding="utf-8")
    OUT_LANGS.write_text("\n".join(langs) + "\n", encoding="utf-8")

    provenance = {
        "source": SOURCE_URL,
        "source_file": "0000.parquet (refs/convert/parquet, default/test)",
        "parquet_sha256": hashlib.sha256(PARQUET.read_bytes()).hexdigest(),
        "categories_included": CATEGORIES,
        "categories_excluded": [
            "arxiv_cs", "arxiv_math", "arxiv_other", "arxiv_physics",
            "biorxiv_all", "github_cpp", "github_javascript",
            "github_markdown", "github_other", "github_python",
        ],
        "nonenglish_language_filter": "Germanic + Romance mix, via metadata.language",
        "languages_kept": dict(sorted(kept_lang.items())),
        "languages_dropped": dict(sorted(dropped_lang.items(), key=lambda kv: -kv[1])),
        "text_field": "untruncated_content",
        "tokenizer": WORD_RE.pattern,
        "max_bytes": MAX_BYTES,
        "word_list_is_frequency_weighted": True,
        "note": ("Corpus-frequency word list: each occurrence in source prose "
                 "is kept, not deduplicated. Case is preserved as it appears "
                 "in the text (sentence-initial capitals included)."),
        "n_documents": len(rows),
        "n_word_occurrences": len(words),
        "occurrences_per_language": dict(sorted(Counter(langs).items())),
        "language_labels_file": "data/words.lang.txt (one code per line, "
                                "aligned with words.txt; the external context "
                                "for PLAN Q3)",
        "n_distinct_words": len(set(words)),
        "build_script": "scripts/build_wordlist.py",
    }
    OUT_PROVENANCE.write_text(json.dumps(provenance, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"wrote {OUT_WORDS} ({len(words)} lines) and {OUT_PROVENANCE}")


if __name__ == "__main__":
    main()
