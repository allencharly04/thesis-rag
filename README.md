# Thesis RAG

Semantic Q&A over a folder of scientific PDFs. Drop papers in, ask questions, get answers with page-level citations.

Built originally to interrogate my own M.Sc. thesis (real-time digital twin for a concentrated solar power plant, DLR Jülich) and the 15 papers it cites — useful during paper revision and interview prep — but the ingestion pipeline is generic and works on any folder of PDFs.

![Architecture](docs/architecture.svg)

## Why this exists

Most portfolio RAG projects are demos over Wikipedia or a single PDF. The interesting problems only show up when you point a RAG system at a stack of real scientific papers:

- Naive chunking splits equations, captions, and table rows in unhelpful places
- Questions like *"compare the architectures evaluated"* pull fragments from unrelated sections
- "Section 3.2 of paper X" matters more than "somewhere in the doc"

This is the v1 (Path A) build: token-based chunking with page-aware boundaries and dense retrieval. It's fast to build, deploys to free Streamlit Cloud, and is already useful. A structure-aware v2 (Path B — section-hierarchy chunking, hybrid BM25+dense) is the planned upgrade once I've used v1 enough to know exactly where it falls short.

## Stack and why

| Component        | Choice                                  | Why                                                                 |
|------------------|-----------------------------------------|---------------------------------------------------------------------|
| PDF parsing      | `pypdf`                                  | Pure Python, no system deps, page-level extraction                  |
| Chunking         | `tiktoken` (cl100k_base) + word fallback | Accurate token counts; falls back gracefully on locked-down deploys |
| Embeddings       | `all-MiniLM-L6-v2` (sentence-transformers) | 384-dim, ~90 MB, runs CPU-fine, good enough for retrieval           |
| Vector store     | ChromaDB (file-backed)                   | Zero infra, file-portable, no Pinecone/Weaviate vendor lock-in      |
| Generation       | Groq (`llama-3.3-70b-versatile`)         | Free tier, ~300 tok/s output, no GPU needed                         |
| UI               | Streamlit                                | Same stack as my live stock dashboard, deploys to Streamlit Cloud   |

**Things I deliberately did not use:** LangChain (over-engineered for this), Pinecone (free tier is small and I don't need vendor scale), OpenAI embeddings (sentence-transformers is free and good enough).

## How it works

```
PDFs ──► pypdf ──► (page_num, text) ──► chunker ──► chunks ──► MiniLM ──► embeddings
                                            │                                 │
                                            └─────► metadata ─────────────────┤
                                                                              ▼
                                                                          ChromaDB
                                                                              │
                                                          ┌───────────────────┘
                                                          ▼
user query ──► MiniLM ──► top-k cosine ──► [Source N] prompt ──► Groq ──► streamed answer + citations
```

Chunks carry their `(source, page_start, page_end, chunk_index)` as metadata, so when a chunk that spans pages 4–5 of `thesis.pdf` is retrieved, the answer can cite *"thesis.pdf (pp. 4-5)"* instead of just naming the file.

The Groq prompt instructs the model to (a) cite inline as `[Source 1]`, `[Source 2, 3]`, (b) refuse to answer if the context doesn't support it, and (c) not cite sources it didn't use.

## Quick start

```bash
git clone https://github.com/allencharly04/thesis-rag.git
cd thesis-rag

conda env create -f environment.yml
conda activate thesis-rag

cp .env.example .env
# Edit .env and add your Groq key (free at https://console.groq.com)

# Drop your PDFs into data/pdfs/, then:
python launch.py --index
```

That builds the index and opens the Streamlit UI at `http://localhost:8501`.

### Subsequent runs

```bash
python launch.py            # just opens the UI (uses existing index)
python launch.py --index    # adds any new PDFs (idempotent — existing chunks are skipped)
python launch.py --index --rebuild   # nukes the index and starts over
```

## Project layout

```
thesis-rag/
├── launch.py              # single-command entry point
├── config.py              # all paths, model names, chunk sizes
├── ingest/
│   ├── pdf_loader.py      # pypdf + page tracking
│   ├── chunker.py         # token chunking with overlap, page-aware
│   └── indexer.py         # python -m ingest.indexer
├── retrieve/
│   ├── retriever.py       # ChromaDB top-k cosine search
│   └── generator.py       # Groq streaming with citation prompt
└── app/
    └── streamlit_app.py   # chat UI with collapsible source view
```

## Design notes

**Chunking parameters.** 500-token chunks with 75-token overlap. The overlap matters: a fact stated across a paragraph break would otherwise land in the dead zone between chunks. 500 tokens is large enough to hold a typical equation derivation or a short subsection, small enough that a 5-chunk retrieval comfortably fits Groq's context.

**Idempotent indexing.** Each chunk gets a stable ID derived from `md5(filename) + chunk_index`. Re-running the indexer skips existing chunks, so adding a single new paper is fast. (Caveat: if a PDF's content changes but the filename doesn't, you need `--rebuild`.)

**Citation provenance.** Sources are shown in collapsible panels under each answer with the full retrieved chunk text and a similarity score. This is the single most useful UX choice for anyone who actually uses RAG seriously — you can verify the model didn't hallucinate by clicking a source and reading what it actually saw.

**Streaming.** Answers stream token-by-token via Groq's SSE, which makes the UI feel alive even on long answers. The first token typically arrives in well under a second.

**Tokenizer fallback.** If `tiktoken` can't download its BPE file (some locked-down deploy environments), the chunker silently falls back to word-based chunking. Chunks come out slightly larger but retrieval still works. This was added after hitting the failure mode in a sandbox.

## Known limitations (honest list)

1. **Naive chunking breaks structured content.** Equations, multi-line table rows, and figure captions get split awkwardly. This is the main motivation for the planned Path B upgrade.
2. **No reranking.** The top-k from cosine similarity is what goes into the prompt. A small cross-encoder rerank would noticeably improve relevance — on the v2 list.
3. **No query rewriting.** If you ask *"and what about the second one?"* the retriever sees only that text, not the conversation. Multi-turn refinement is on the v2 list.
4. **PyPDF text extraction is okay, not great.** Two-column layouts and PDFs with embedded images of text (scanned papers) come out badly. `marker` or `unstructured` would do much better here, also v2.

## Roadmap

- [ ] **v1.1**: cross-encoder rerank, query rewriting for multi-turn
- [ ] **v2 (Path B)**: structure-aware chunking with section hierarchy preserved
- [ ] **v2.1**: hybrid retrieval (BM25 + dense)
- [ ] **v2.2**: figure/table extraction with separate indexing path

## Roles this demonstrates relevance for

ML/AI Werkstudent or internship roles that mention any of: RAG, vector databases, semantic search, LLM orchestration, embeddings, scientific document processing, retrieval evaluation, or production LLM apps.

---

Built by [Allen Charly](https://github.com/allencharly04). Part of a portfolio of agents at `D:\allen\Agents\`.
