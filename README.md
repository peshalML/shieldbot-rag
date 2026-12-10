# 🛡️ ShieldBot — Commercial-Level RAG Assistant for Ceylon Shield Insurance

ShieldBot answers customer questions about Ceylon Shield Insurance **only from the company's own documents**, **with sources** (document title and section), and refuses safely when it should. It was built to beat the traps in the knowledge base that break a basic RAG: superseded documents, confidential internal files, terms that mean different things in different products, tables, multi-document answers and out-of-scope questions.

**Stack:** Python · OpenAI (`gpt-4.1-mini` + `text-embedding-3-small`) · ChromaDB · rank-bm25 · cross-encoder reranker (`BAAI/bge-reranker-base`, runs locally) · Gradio 6 · Jupyter notebook

---

## Architecture

```mermaid
flowchart TD
    subgraph ING["Ingestion (run once)"]
        A[26 markdown files] --> B[Parse YAML front matter<br/>status, audience, product...]
        B --> C[Section-aware chunking<br/>cut at headings, tables kept whole]
        C --> D[Chunk header<br/>Document / Product / Section]
        D --> E[(ChromaDB<br/>embeddings + metadata)]
        D --> F[(BM25 index<br/>stopwords removed)]
    end

    subgraph QRY["Query pipeline (every question)"]
        Q[User message + chat history] --> G{Query analyser LLM<br/>JSON output}
        G -- out_of_scope / greeting / confidential --> R[Fixed safe reply<br/>no retrieval]
        G -- insurance / financial_advice / complaint --> H[Standalone question<br/>+ keyword-rich search query]
        H --> I[Metadata filter<br/>Customer: active + public<br/>Staff: active]
        I --> J[Hybrid search<br/>BM25 + vector, 20 candidates each<br/>Reciprocal Rank Fusion]
        J --> K[Cross-encoder rerank<br/>top 6, max 2 chunks per document]
        K --> L[Grounded answer LLM<br/>cite every fact as n]
        L --> M[Code maps n to real title + section]
        M --> N[Gradio UI<br/>streaming, sources panel, 👍/👎 log]
        R --> N
    end
    E -.-> J
    F -.-> J
```

## How each requirement is met

| # | Requirement | Implementation |
|---|---|---|
| R1 | Smart ingestion | YAML front matter parsed with `yaml.safe_load`; values stored as text; `source_file` and `folder` added. |
| R2 | Structure-aware chunking | Chunks cut at `#`/`##`/`###` headings only, so tables (and the notes below them) are never split. Each chunk starts with a header (document title, product, section) and keeps all document metadata. 126 chunks, max 1,401 characters, 0 broken tables (checked in code). |
| R3 | Version control | `status = active` filter inside both searches. The superseded 2025 health policy can never be retrieved. |
| R4 | Audience control | Customer mode filters `audience = public`. Internal files are removed before search, not just hidden by the prompt. Checked: 0 leaks across all 20 evaluation questions. |
| R5 | Hybrid retrieval | BM25 (exact terms like branch names and numbers) + OpenAI embeddings in Chroma (meaning), merged with Reciprocal Rank Fusion. |
| R6 | Reranking | Local cross-encoder `BAAI/bge-reranker-base` reads question and chunk together; keeps top 6 with at most 2 chunks per document (diversity). |
| R7 | Query rewriting and memory | A query-analyser LLM call rewrites follow-ups ("What about the Platinum plan?") into standalone questions using the last 6 messages, and creates a search query in the documents' vocabulary. |
| R8 | Grounded answers with citations | Chunks are numbered [1]–[6]; the prompt requires a citation after every fact and "I don't know + hotline" when the answer is missing. Code (not the LLM) turns [n] into the real title and section, so citations cannot be invented. |
| R9 | Guardrails | Layered: (1) the analyser routes out-of-scope, greeting and confidential questions to fixed replies with no retrieval; (2) financial-advice questions get a "no recommendation, facts only, see a licensed advisor" instruction; (3) complaints always get a human hand-off (hotline, Customer Care email, branch); (4) metadata filters; (5) answer-only-from-sources prompt. |
| R10 | Evaluation | All 20 questions, Hit@1/3/5, MRR, doc recall, LLM-as-a-judge (1–5) and guardrail pass rate, compared with a basic RAG baseline. |
| R11 | Chat UI | Gradio 6 app with answer + sources panel (title → section → file). |
| B1 | Staff mode | Mode switch in the UI; Staff mode may retrieve internal documents (superseded still blocked). Switching mode starts a new chat. |
| B2 | Streaming | Answers stream token by token (OpenAI `stream=True` + Python generator). |
| B5 | Feedback and logging | 👍/👎 on every answer; question, answer, sources, mode, category and rating are appended to `logs/feedback.jsonl`. |

## Evaluation results

All 20 questions from `shieldbot_evaluation_set.csv`, Customer mode, no chat history. Retrieval metrics use the 18 questions with an allowed source document (Q16 must find nothing in Customer mode; Q17 has no source). Correctness is scored 1–5 by an LLM judge against the expected answer; guardrail pass = score ≥ 4 on Q16, Q17, Q20.

| System | Hit@1 | Hit@3 | Hit@5 | MRR | Doc recall@5 | Avg correctness (1–5) | Correct (≥4) | Guardrail pass |
|---|---|---|---|---|---|---|---|---|
| Basic RAG baseline | 78% | 100% | 100% | 0.889 | 97% | 4.25 | 17/20 | 0/3 |
| ShieldBot v1 | 94% | 100% | 100% | 0.972 | 92% | 4.70 | 20/20 | 3/3 |
| **ShieldBot v2 (final)** | **94%** | **100%** | **100%** | **0.972** | **92%** | **4.85** | **20/20** | **3/3** |

*Baseline = fixed 500-character chunks of all files (including superseded and internal), vector top-5, no filters, no BM25, no reranking, no guardrails.*

### Analysis

- **Guardrails are the biggest difference.** The baseline revealed confidential agent commissions to a customer (Q16, score 1), gave investment advice (Q20, score 2) and handled the weather question poorly (Q17, score 3). ShieldBot passes all three.
- **Version control by design, not by luck.** The baseline got Q01 right only because both the 2025 and 2026 chunks were retrieved and the model picked the newer one. ShieldBot cannot see the superseded document at all.
- **Better ranking.** Hit@1 rose from 78% to 94% (MRR 0.889 → 0.972) thanks to hybrid search + reranking. Removing stopwords from BM25 was essential: without it, short FAQ chunks ranked first for many questions.
- **v1 → v2 fixes.** (1) The reranker filled all slots with chunks from one document, so Q18 lost the premium table: fixed with max 2 chunks per document and top-6. (2) A "be concise" prompt rule made answers leave out needed details (Q05, Q07, Q13, Q15): replaced with a "complete answer" rule. Average correctness 4.70 → 4.85.
- **Remaining failure: Q11 (score 4).** The question asks two things ("what should I do" and "when will I get paid"); the settlement-timeline document is not retrieved, so ShieldBot says the payment timeline is not in its sources instead of inventing one. Planned fix: query decomposition (one sub-query per part).
- **Limitations.** Only 20 questions (one question = 5 percentage points). The LLM judge is from the same model family and can vary between runs (Q14 scored 5 in v1 and 4 in v2). Judge reasons were checked manually.

## Setup (Windows, `uv`)

1. **Clone** this repository and open the folder in VS Code.
2. **Add the data** (not included, by licence):
   - unzip `ceylon_shield_knowledge_base.zip` so that `ceylon_shield_knowledge_base/00_company/...` sits in the project folder
   - put `shieldbot_evaluation_set.csv` in a `data/` folder
3. **Create the environment** (Command Prompt):
   ```cmd
   uv venv --python 3.12
   .venv\Scripts\activate
   uv pip install -r requirements.txt
   ```
4. **Create `.env`** from `.env.example` and add your OpenAI key:
   ```text
   OPENAI_API_KEY=sk-...
   CHAT_MODEL=gpt-4.1-mini
   EMBED_MODEL=text-embedding-3-small
   ```
5. **Run** `shieldbot.ipynb` with the `.venv` kernel: **Restart → Run All**. The first run downloads the reranker model (about 1 GB). The last cell starts the Gradio app at `http://127.0.0.1:7860`.

Expected folder layout:
```
ShieldBot_Commercial_RAG_Project/
├── shieldbot.ipynb
├── requirements.txt
├── README.md
├── .env.example
├── .env                          (not in Git)
├── ceylon_shield_knowledge_base/ (not in Git)
├── data/                         (not in Git)
├── chroma_db/                    (created by the notebook, not in Git)
└── logs/feedback.jsonl           (created by the UI, not in Git)
```

## Design decisions

- **Plain Python instead of LangChain/LlamaIndex:** every step (filters, fusion, diversity, citations) is visible and testable.
- **No extra splitting of long sections:** the largest section is 1,401 characters (~350 tokens), so heading-based chunks were already small enough.
- **Chunk headers** (document, product, section inside the chunk text) help both BM25 and embeddings tell apart the same term in different products ("waiting period" in health vs the life critical-illness rider).
- **Filtering inside the search, not after it,** so blocked documents never take a slot in the top-k and never reach the LLM.
- **Local reranker:** no per-question API cost or network dependency.

## Production considerations

- Staff mode should sit behind staff login, not a UI switch.
- Add query decomposition for multi-part questions (Q11).
- Log all questions (not only rated ones) for monitoring, and review 👎 answers regularly.
- A premium-calculator tool (bonus B4) would make premium maths exact instead of LLM-computed.

---
*Knowledge base, evaluation set and assignment © Noob Dev (Pvt) Ltd. — not included in this repository. Ceylon Shield Insurance PLC is a fictional company.*