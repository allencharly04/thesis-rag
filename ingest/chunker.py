"""Chunk text into overlapping windows by token count.

Path A (current): naive token chunking that respects page boundaries.
Path B (future): swap this module for structure-aware chunking
(unstructured/marker), keep the same return signature.
"""
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    page_start: int
    page_end: int
    chunk_index: int  # position within the document


# Try tiktoken first (accurate), fall back to word-based if it can't download
# its BPE file (happens on locked-down deploy environments).
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
    _USE_TIKTOKEN = True
except Exception as e:
    print(f"[chunker] tiktoken unavailable ({type(e).__name__}); "
          f"falling back to word-based chunking.")
    _ENC = None
    _USE_TIKTOKEN = False


def _tokenize(text: str) -> list:
    if _USE_TIKTOKEN:
        return _ENC.encode(text)
    # Word-based fallback. Roughly 0.75 words per token, so callers passing
    # chunk_size=500 in tokens get ~375 words — close enough for retrieval.
    return text.split()


def _detokenize(tokens: list) -> str:
    if _USE_TIKTOKEN:
        return _ENC.decode(tokens)
    return " ".join(tokens)


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 500,
    overlap: int = 75,
) -> list[Chunk]:
    """Concatenate pages, then chunk by tokens with overlap.

    Each chunk records the page range it spans, so citations can point at
    "p. 4-5" instead of just "somewhere in the doc".
    """
    if not pages:
        return []

    # Build a single token stream with a parallel array of page numbers
    all_tokens: list[int] = []
    page_per_token: list[int] = []
    for page_num, text in pages:
        toks = _tokenize(text + " ")
        all_tokens.extend(toks)
        page_per_token.extend([page_num] * len(toks))

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("chunk_size must be greater than overlap")

    idx = 0
    chunk_index = 0
    while idx < len(all_tokens):
        end = min(idx + chunk_size, len(all_tokens))
        window = all_tokens[idx:end]
        pages_in_window = page_per_token[idx:end]
        chunks.append(
            Chunk(
                text=_detokenize(window).strip(),
                page_start=pages_in_window[0],
                page_end=pages_in_window[-1],
                chunk_index=chunk_index,
            )
        )
        chunk_index += 1
        if end == len(all_tokens):
            break
        idx += step

    return chunks
