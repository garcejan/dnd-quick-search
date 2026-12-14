# D&D Quick Search

Answers questions about the D&D 5e rules in plain language and cites the wiki page behind every fact.

```
$ uv run dnd ask "How much damage does Fireball deal?"
A target takes **8d6 fire damage** on a failed Dexterity saving throw, or half as much damage on a
successful one [1].

When cast using a spell slot of 4th level or higher, the damage increases by 1d6 for each slot level
above 3rd [1].

Sources:
  [1] Fireball — https://dnd5e.wikidot.com/spell:fireball

(1383 ms)
```

It is a retrieval-augmented generation (RAG) system that runs from start to finish: a polite crawler mirrors
[dnd5e.wikidot.com](https://dnd5e.wikidot.com) into Postgres, a page-type-aware chunker and a local embedding
model build the index, hybrid search (BM25-style full-text + pgvector, fused with Reciprocal Rank Fusion)
finds the sources, and Gemini writes a cited answer. A FastAPI web app streams the answer, behind a
password, with rate limits and a daily cost cap. Next to the search, every question is labeled with its topic
by a keyword classifier and a Cloudflare Workers AI decision model (Clef), without delaying the answer.

| | |
|---|---|
| **Corpus** | 2,553 live wiki pages → 7,424 chunks (spells, classes, subclasses, lineages, feats, items …) |
| **Retrieval quality** | hybrid **hit@5 0.95, MRR 0.87** on a 42-question golden set (vs. 0.79 / 0.66 for full-text alone) |
| **Running cost** | indexing and search: $0 (local embeddings); one Gemini call per new question, capped per day |
| **Stack** | Python 3.15 · FastAPI · PostgreSQL 17 + pgvector · SQLAlchemy 2 + Alembic · LangChain (LCEL) · sentence-transformers · Gemini · Cloudflare Workers AI (Clef) · Langfuse · React + Vite · uv · Docker · GitHub Actions |
| **Quality gates** | 110 tests (unit + real Postgres), ruff, mypy, Docker build + Trivy scan, CodeQL, gitleaks, dependency review on every PR |

The code is under the [MIT License](LICENSE). Wiki content is licensed under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Every chunk
keeps its source URL, and every answer links back to it.

## Run it locally

You need [uv](https://docs.astral.sh/uv/), Docker, Node 22+ and a free
[Google AI Studio](https://aistudio.google.com/apikey) API key (used only to write answers). Copy `.env.example`
to `.env` and set `GOOGLE_API_KEY` in it, then run:

```bash
uv sync && npm --prefix frontend ci && npm --prefix frontend run build
docker compose up -d db                                  # Postgres + pgvector on localhost:5433
uv run dnd db upgrade && uv run dnd ingest import && uv run dnd ingest index
uv run dnd serve                                         # open http://127.0.0.1:8000, password: dev
```

The first `ingest index` downloads a 440 MB embedding model and takes a few minutes. After that, only
`docker compose up -d db` and `uv run dnd serve` are needed. Details and options are in
[§8 Quick start](#8-quick-start).

---

## Contents

1. [The problem, and where AI belongs in it](#1-the-problem-and-where-ai-belongs-in-it)
2. [Tech stack and architecture](#2-tech-stack-and-architecture)
3. [Key decisions and trade-offs](#3-key-decisions-and-trade-offs)
4. [Retrieval in detail](#4-retrieval-in-detail)
5. [Evaluation](#5-evaluation)
6. [Answer generation and guardrails](#6-answer-generation-and-guardrails)
7. [Running it in production: cost, security, failure modes](#7-running-it-in-production-cost-security-failure-modes)
8. [Quick start](#8-quick-start)
9. [CLI, API and configuration](#9-cli-api-and-configuration)
10. [Development, tests and CI](#10-development-tests-and-ci)
11. [Project layout](#11-project-layout)
12. [Status and roadmap](#12-status-and-roadmap)

---

## 1. The problem, and where AI belongs in it

Rules questions come up mid-game ("can I counterspell a counterspell?", "what does the Sentinel feat do?").
The wiki has the answers, but they are spread over 2,500+ pages and its own search only matches titles.
The goal: **a correct answer in a few seconds, with a link you can check**, and an app that still works when
the wiki is down.

Most of the pipeline is deliberately **not** AI. The LLM is used for one step only: turning retrieved text
into a short answer.

| Step | How it's done | Why not an LLM |
|---|---|---|
| Finding pages | `sitemap.xml` + `<lastmod>` diff | Deterministic, incremental, free |
| Parsing, metadata | BeautifulSoup + rules per page type (spell level, school, classes, UA/homebrew flags) | The HTML is regular; rules are exact and testable |
| Chunking | Heading-aware splitter that never cuts a table row | Same input → same chunks; re-index only what changed |
| Category of a page | URL slug taxonomy (`spell:fireball` → `spell`) | 100% accurate, no cost |
| Search | SQL full-text + vector similarity, RRF fusion | Measurable with hit@k / MRR; ~no latency or cost |
| Filtering UA / homebrew | Metadata flags in the `WHERE` clause | A hard rule, not a suggestion in a prompt |
| Topic of a question | Page-title lookup + keywords, and Clef, a decision model that only picks one of 12 labels | Picking a label needs no text generation: faster, cheaper, and nothing to parse |
| **Writing the answer** | **Gemini, grounded in the retrieved sources, with citations** | This is the part that needs language understanding |

The one AI-heavy component that is *not* an LLM is the embedding model, and that runs locally.

## 2. Tech stack and architecture

### 2.1 Tech stack

| Layer | Technology | Role |
|---|---|---|
| Language and tooling | **Python 3.15**, **uv** (lockfile, CPU-only PyTorch on Linux), ruff, mypy, pytest | One locked environment for laptop, CI and image |
| Web and API | **FastAPI**, Uvicorn, Pydantic v2, Jinja2 | JSON API, Server-Sent Events streaming, OpenAPI docs at `/docs`, server-rendered pages |
| Frontend | **React 19**, **Vite**, TypeScript, Tailwind CSS, Motion, React Three Fiber, react-markdown | Streaming UI, citation links, 👍/👎; built into static files the API serves, so a strict CSP allows no third-party scripts |
| CLI | **Typer** | `dnd db / ingest / search / ask / serve / auth / logs / intent / stats` |
| Database | **PostgreSQL 17** + **pgvector** (HNSW, cosine), `tsvector` + GIN | Raw pages, chunks, full-text and vector indexes, query log, answer cache: one store |
| Data access | **SQLAlchemy 2**, psycopg 3, **Alembic** | ORM for ingest, hand-written SQL for search, versioned migrations |
| Crawling and parsing | httpx, tenacity, BeautifulSoup, markdownify | Polite fetcher (1 req/s, retries with backoff), HTML → Markdown + metadata |
| Embeddings | **sentence-transformers** + PyTorch, `BAAI/bge-base-en-v1.5` (768 dims) | Runs locally on the Apple GPU or the CPU; Gemini `gemini-embedding-001` as an option |
| LLM and orchestration | **LangChain** (`init_chat_model`, LCEL, custom `BaseRetriever`), **Gemini 2.5 Flash** | Grounded answer with citations, token streaming; the model is a setting |
| Query classification | Keyword rules + **Cloudflare Workers AI** `@cf/cloudflare/clef-2` (httpx) | Topic label per question, in the background; a daily neuron budget keeps it in the free tier |
| Security | argon2-cffi, itsdangerous, custom middleware | Password hash, signed session cookie, Origin check, CSP and other headers |
| Observability | **Langfuse** (LangChain callback), `/healthz`, `/readyz`, `query_log` | Traces when keys are set; health probes; per-question latency and feedback |
| Local infrastructure | **Docker Compose** (`pgvector/pgvector:pg17`) | Database on `localhost:5433` |
| CI and supply chain | **GitHub Actions**, CodeQL, gitleaks, dependency review, Dependabot | Lint, types and tests on every PR; security scans; weekly dependency updates |
| Target platform (planned) | Docker, **Azure**: AKS, PostgreSQL Flexible Server, Container Registry, Key Vault, Workload Identity, Blob Storage; Bicep, Kustomize | See §2.4 |

### 2.2 Current architecture

Everything runs on one machine. The API and the CLI are the same Python package; the database runs in Docker.

```mermaid
flowchart TB
    user(["User"])

    subgraph local["Developer machine"]
        browser["Browser<br/>web UI"]
        cli["dnd CLI<br/>ingest · search · ask"]
        subgraph app["dnd serve · Uvicorn, 1 process"]
            web["FastAPI routes + middleware<br/>Origin check · CSP · cookie auth<br/>rate limits in memory"]
            qa["QAService<br/>answer cache · daily cap · query log"]
            intent["Intent classifiers<br/>rules + Clef, in the background"]
            rag["RagService · LCEL chain<br/>HybridRetriever<br/>bge-base-en-v1.5 embedder, in process"]
        end
        subgraph compose["Docker Compose"]
            pg[("PostgreSQL 17 + pgvector<br/>raw_pages · chunks · fts_lexemes<br/>query_log · answer_cache · ingest_runs<br/>query_classifications · inference_usage")]
        end
        snap[/"data/snapshot/<br/>pages.jsonl.gz"/]
    end

    subgraph ext["External services"]
        wiki["dnd5e.wikidot.com"]
        gemini["Gemini API"]
        cf["Cloudflare Workers AI<br/>Clef"]
        hf["Hugging Face Hub"]
        lf["Langfuse<br/>optional"]
    end

    subgraph gh["GitHub"]
        ci["Actions: CI<br/>ruff · mypy · pytest + pgvector"]
        sec["Actions: Security<br/>CodeQL · gitleaks · dep review"]
    end

    user --> browser -- "HTTP + SSE" --> web --> qa --> rag
    qa --> intent
    intent -- "HTTPS" --> cf
    intent -- "labels, neuron usage" --> pg
    user --> cli
    rag -- "hybrid search, one SQL query" --> pg
    qa --> pg
    rag -- "HTTPS" --> gemini
    rag -.-> lf
    cli -- "crawl, 1 req/s" --> wiki
    cli -- "upsert pages, chunks" --> pg
    cli <--> snap
    rag -. "model download" .-> hf
    cli -. "model download" .-> hf
```

### 2.3 Request and ingest flow

```mermaid
flowchart TB
    subgraph ingest["Ingest · dnd ingest run"]
        direction LR
        sm["sitemap.xml<br/>diff by lastmod"] --> fetch["Polite fetcher<br/>1 req/s, retries"]
        fetch --> parse["Parser<br/>HTML → Markdown<br/>+ metadata"]
        parse --> rp[("raw_pages")]
        rp --> chunk["Chunker<br/>page-type aware"]
        chunk --> embed["Embedder<br/>only changed chunks"]
        embed --> ch[("chunks<br/>tsvector + vector(768)<br/>fts_lexemes")]
    end

    subgraph ask["Question · POST /ask/stream"]
        direction LR
        q["Question"] --> cache{"In answer<br/>cache?"}
        cache -- "no" --> search["Hybrid search<br/>full-text + vector<br/>RRF"]
        search --> cap{"Daily cap<br/>reached?"}
        cap -- "no" --> llm["Gemini<br/>prompt + numbered<br/>sources"]
        llm --> stream["Streamed answer<br/>with citations"]
        cap -- "yes" --> srcs["Sources only"]
        cache -- "yes" --> cached["Cached answer"]
        stream --> log[("query_log<br/>answer_cache")]
        srcs --> log
        cached --> log
    end

    ingest -- "search reads chunks and word statistics" --> ask
```

**Request path:** check the session cookie and rate limits → look up the answer cache → hybrid search (one
SQL statement) → send the sources to the browser right away as a Server-Sent Event → stream the LLM tokens →
log the question, the retrieved pages and the latency, and cache the answer.

**Ingest path:** crawl only pages whose sitemap date changed → re-chunk only pages whose content hash
changed → re-embed only chunks whose text (or the embedding model) changed → refresh word statistics → clear
the answer cache. A re-run with no changes makes no network calls and embeds nothing.

### 2.4 Target architecture (Azure, planned)

The application code doesn't change; only the packaging, infrastructure and CI/CD do. One Docker image has
two entrypoints: `dnd serve` for the API, and `dnd ingest run` for the scheduled job. The full design is in
[PLAN.md §10–11](PLAN.md).

```mermaid
flowchart TB
    user(["User"])
    actions["GitHub Actions<br/>ci · security · deploy · infra · eval · snapshot"]

    subgraph az["Azure · one resource group · infrastructure as code in Bicep"]
        agc["Application Gateway for Containers<br/>TLS · Gateway API · no SSE buffering"]
        subgraph vnet["Virtual network"]
            subgraph aks["AKS cluster · Workload Identity"]
                direction LR
                api["Deployment dnd-api<br/>2+ replicas · autoscaling<br/>probes /readyz, /healthz<br/>embedding model baked in"]
                cron["CronJob dnd-ingest<br/>weekly: crawl → index → export"]
                mig["Job dnd-migrate<br/>alembic upgrade head"]
            end
            subgraph data["Private data tier"]
                direction LR
                pg[("PostgreSQL Flexible Server<br/>PG 17 + pgvector · backups")]
                redis[("Azure Managed Redis<br/>shared rate limits<br/>once scaled out")]
            end
        end
        subgraph platform["Platform services"]
            acr["Container Registry"]
            kv["Key Vault<br/>secrets via CSI driver"]
            blob["Blob Storage<br/>wiki snapshots"]
            logs["Log Analytics<br/>Container Insights"]
            acr ~~~ blob
            kv ~~~ logs
        end
    end

    subgraph ext["External services"]
        gemini["Gemini API"]
        wiki["dnd5e.wikidot.com"]
        lf["Langfuse"]
        gemini ~~~ wiki ~~~ lf
    end

    user -- "HTTPS" --> agc --> api
    actions -- "OIDC: deploy after approval<br/>migrate → rollout → smoke test<br/>auto-rollback on failure" --> aks
    actions -- "OIDC: push image" --> acr
    api --> pg
    api -.-> redis
    mig --> pg
    cron --> pg
    aks --> platform
    api --> gemini
    api -.-> lf
    cron --> wiki
```

| Concern | Today | Target |
|---|---|---|
| Packaging | `uv run` on a laptop | One Docker image (non-root, model baked in), tagged with the commit SHA in Container Registry |
| Compute | One Uvicorn process | AKS Deployment, 2+ replicas with autoscaling; ingest as a CronJob, migrations as a one-off Job |
| Database | Postgres in Docker Compose | PostgreSQL Flexible Server with pgvector, private network access only, built-in backups |
| Secrets | `.env` file | Key Vault, mounted through the CSI driver with Workload Identity; no secrets in GitHub or in manifests |
| Ingress | `http://127.0.0.1:8000` | Application Gateway for Containers with TLS; forwards client IPs and doesn't buffer SSE streams |
| Rate limits | In memory, per process | Shared store (Redis) once there is more than one replica |
| Wiki snapshot | `dnd ingest export` by hand | Exported to Blob after each ingest run; a weekly workflow opens a PR with it |
| CI/CD | CI and security scans on every PR | Plus image build and Trivy scan, deploy on merge to `main` with approval, OIDC instead of cloud keys, smoke test and automatic rollback, nightly eval against production |
| Observability | `query_log`, health probes, optional Langfuse | Langfuse traces, Container Insights logs and metrics, an alert when the nightly eval drops |

**Why AKS and not something smaller:** for one API and one scheduled job,
**Azure Container Apps** would be cheaper and simpler: an app with revisions and scale-to-zero, and Container
Apps Jobs for ingest and migrations. The image, configuration and database stay the same either way, so the
choice affects only the infrastructure code. The plan uses AKS because the deployment is already written as
Kustomize manifests (Deployment, CronJob, migration Job) and is meant to move to GitOps with Flux later.

### 2.5 Database schema

One PostgreSQL 17 database holds everything, with the `vector` (pgvector 0.8) and `pg_trgm` extensions. The
schema is created by five Alembic migrations in
[`src/dnd_search/db/migrations/versions/`](src/dnd_search/db/migrations/versions/), written as plain SQL.

```mermaid
erDiagram
    raw_pages ||--o{ chunks : "split into"
    chunks }o..o{ fts_lexemes : "word counts from tsv"
    query_log }o..o{ raw_pages : "retrieved (JSON list of URLs)"
    answer_cache |o..o{ query_log : "same question served from cache"
    query_log ||--o{ query_classifications : "labels per classifier"
    query_log ||--o| query_labels : "hand-checked label"

    raw_pages {
        text url PK "page URL"
        text slug "spell:fireball"
        text category "spell, class, subclass, item, ..."
        text title
        text html "page-content div only"
        text markdown "parsed, normalized"
        jsonb meta "level, school, classes, is_ua, is_homebrew, ..."
        text content_hash "sha256 of markdown"
        text indexed_hash "content_hash at last index run"
        timestamptz sitemap_lastmod "drives incremental crawl"
        timestamptz fetched_at
        timestamptz last_seen_at
        int missing_runs "soft delete after 2"
        timestamptz deleted_at
        text status "ok, redirect, http_error, parse_error"
    }

    chunks {
        bigserial id PK
        text page_url FK "raw_pages.url, on delete cascade"
        int ord "UK with page_url"
        text title "copied from page"
        text category "copied from page, filter"
        text heading_path "Wizard > Arcane Recovery"
        text content "context line + body"
        boolean is_ua "filter"
        boolean is_homebrew "filter"
        jsonb meta
        tsvector tsv "generated: title A, heading B, body C"
        vector embedding "768 dims, HNSW cosine"
        text embed_model "re-embed when it changes"
        text content_hash "re-embed when it changes"
    }

    fts_lexemes {
        text word PK "stemmed word"
        int ndoc "chunks containing it, for IDF"
    }

    query_log {
        uuid id PK "query_id returned to the UI"
        timestamptz ts
        text session_id "from the login cookie, no IP"
        text query
        jsonb filters
        text trace_id "Langfuse trace (= id), when traced"
        jsonb retrieved "url and category of each source"
        text_array retrieved_categories
        boolean answered
        boolean llm_used "counts toward the daily cap"
        boolean cached
        int latency_ms
        smallint feedback "-1 or 1"
    }

    answer_cache {
        text key PK "sha256 of question, filters, k, model, prompt version"
        text answer
        jsonb sources "chunks the answer cites"
        timestamptz created_at "TTL 7 days"
    }

    ingest_runs {
        bigserial id PK
        text kind "crawl, index, import"
        timestamptz started_at
        timestamptz finished_at
        jsonb stats "pages fetched, chunks embedded, ..."
        jsonb errors
    }

    query_classifications {
        bigserial id PK
        uuid query_id FK
        text classifier "rules, clef, jev"
        text classifier_version
        boolean is_active "routing vs. shadow"
        text primary_category
        real confidence
    }

    query_labels {
        uuid query_id PK, FK
        text primary_category "human or teacher label"
        text labeled_by
    }

    inference_usage {
        date day PK "UTC"
        text provider PK "cloudflare-workers-ai"
        int calls
        bigint input_tokens
        float neurons "vs. INTENT_CLEF_DAILY_NEURONS"
        timestamptz exhausted_at "Cloudflare said: used up"
    }
```

Solid lines are foreign keys. Dotted lines are links kept in data, not enforced by the database. The three
tables at the bottom (M8) were added by migrations that only create new tables, and deleting a `query_log` row
(retention) deletes its labels too. Today's tables, in three groups:

| Group | Table | What it holds | Key points |
|---|---|---|---|
| **Source mirror** | `raw_pages` | One row per wiki page (2,553 live) | `sitemap_lastmod` drives incremental crawls; `content_hash` vs. `indexed_hash` says which pages need re-chunking; `missing_runs` + `deleted_at` give a soft delete, so a wiki outage never removes data |
| **Search index** | `chunks` | One row per chunk (7,424) | Generated `tsvector` with weights (title A, heading B, body C) and a **GIN** index; `vector(768)` with an **HNSW** index (cosine); `category`, `is_ua`, `is_homebrew` copied from the page so filters need no join; `embed_model` + `content_hash` say which chunks need re-embedding |
| | `fts_lexemes` | 13,826 stemmed words with the number of chunks that contain each | Filled from `ts_stat` after every index run; gives the IDF weights for keyword ranking (§4.2) |
| **App and operations** | `query_log` | One row per question | Feedback, the daily answer cap (`llm_used` today), latency and category analytics; no IP addresses; purged after 90 days |
| | `answer_cache` | Answers keyed by a hash of the normalized question, filters, `k`, model and prompt version | 7-day TTL; emptied after every index run that changed something |
| | `ingest_runs` | One row per crawl, index or import run | Counts and errors, for monitoring the scheduled job |
| | `query_classifications` | One label per question per classifier | Which classifier and version, active or shadow, label and confidence; feeds `dnd stats intents` |
| | `query_labels` | A checked label for a logged question | The ground truth for evaluating classifiers on real questions |
| | `inference_usage` | Clef calls, tokens and neurons per UTC day | Enforces `INTENT_CLEF_DAILY_NEURONS`; `exhausted_at` stops calls for the rest of the day when Cloudflare reports the free allocation used up |

**Indexes on `chunks`:** GIN on `tsv` (full-text), HNSW on `embedding` (vector), GIN on `meta`
(`jsonb_path_ops`), B-tree on `category`, and a trigram GIN on `lower(title)`. The trigram index is meant for
fuzzy title matching, which no query uses yet. On the full corpus the `chunks` table with its indexes is about
78 MB (the HNSW index is 29 MB), and `raw_pages` is 12 MB.

**Design choices in the schema:**
- **Denormalized filter columns.** `title`, `category`, `is_ua` and `is_homebrew` are copied into `chunks`, so the
  hybrid search query reads one table.
- **Hashes instead of timestamps for change detection.** A page that the wiki re-saves without changes keeps
  its hash, so nothing is re-chunked or re-embedded.
- **The embedding model is stored per row.** Switching models re-embeds everything automatically. Only a model
  with a different dimension needs a migration (`vector(768)`).
- **Raw HTML is kept.** The parser can change and re-run over the stored pages without crawling again.

## 3. Key decisions and trade-offs

Each decision below is written as a short decision record: the choice, the alternatives, and why.

### 3.1 Postgres + pgvector for raw data *and* the index
- **Chosen:** one Postgres holds raw pages, chunks, the `tsvector` full-text index, the HNSW vector index,
  the query log and the answer cache.
- **Why:** hybrid search becomes **one SQL query**, so there is no second search service to run, back up and
  keep in sync. Raw pages sit next to chunks, so re-chunking or switching embedding models needs no re-crawl.
  Several API replicas share one index (an in-memory BM25 index would be rebuilt in every replica).
- **Rejected:** Chroma/FAISS + in-memory BM25 (quick to start, awkward to deploy, no real keyword ranking);
  Qdrant or Elasticsearch (good, but one more stateful service for a 7k-chunk corpus).
- **Cost of the choice:** Postgres has no built-in BM25, so I wrote BM25-style IDF weighting myself (§4.2).

### 3.2 Local embeddings instead of an embedding API
- **Chosen:** `BAAI/bge-base-en-v1.5` (768 dimensions) via sentence-transformers. It uses the Apple GPU when
  there is one and the CPU otherwise. A full index takes ~3 minutes on a laptop.
- **Why:** the Gemini free tier allows 1,000 embedding requests a day; the corpus is ~7,400 chunks. A local
  model has no quota, no cost, no key, and queries don't leave the machine.
- **Kept open:** `EMBED_PROVIDER=google` still works. Each chunk stores its `embed_model`, so changing the model
  re-embeds automatically on the next index run.
- **Cost of the choice:** a 440 MB model download and ~1.5 GiB of memory for the API process. On Linux,
  PyTorch comes from the CPU-only index (`[tool.uv.sources]`), which avoids ~3 GB of CUDA libraries in an image.

### 3.3 LangChain only where it pays off
- **Used:** `init_chat_model` (the provider is a setting), a custom `BaseRetriever` so search plugs into
  LCEL chains and tracing callbacks, `ChatPromptTemplate`, streaming.
- **Not used:** LangChain's vector stores and text splitters. The SQL and the chunker are ours, so fusion
  weights, filters and table handling are explicit and tested.
- **Not used yet: LangGraph.** The flow is a straight line (retrieve → generate), so plain functions are
  simpler. A graph becomes worth it with branching: a query classifier routing to different strategies,
  a "not enough evidence → reformulate and retry" loop, or human approval steps (see §12).

### 3.4 Page-type-aware chunking
- Spells, feats, backgrounds and items stay **whole** (up to 4,000 chars): they are short, and splitting a
  stat block from its description hurts recall.
- Class, subclass and lineage pages are split **by heading**, and each chunk records its heading path
  (`Wizard > Class Features > Arcane Recovery`).
- **Tables are never cut mid-row.** A too-large table is split by rows, with its header repeated in each part.
- Each chunk starts with a context line (`{title} — {heading path}`), so a short section like
  "Arcane Recovery" can still be found by the class name.

### 3.5 Never overwrite good data with bad
The crawler keeps the old content when a page returns an error or fails to parse. A page that disappears
from the sitemap is soft-deleted only after **two runs in a row** without it. A wiki outage therefore can't
empty the index. `dnd ingest export` / `import` writes and reads a gzipped JSONL snapshot (2.6 MB), so a fresh
database can be seeded with no network access at all.

## 4. Retrieval in detail

Source: [`src/dnd_search/retrieval/hybrid.py`](src/dnd_search/retrieval/hybrid.py). Everything runs in a
single SQL statement made of CTEs.

### 4.1 Why hybrid
- **Full-text** catches exact names and rare words: *Fireball*, *Bag of Holding*, *Sentinel*.
- **Vectors** catch meaning when the words differ: "what can I do when an enemy moves away from me?"
  → Sentinel / opportunity attacks.
- Each side alone misses what the other finds; fusing ranks is cheap and robust.

### 4.2 Keyword side: BM25-style IDF on top of Postgres full-text
Plain `ts_rank` doesn't know which words are rare, so in "how much damage does fireball deal" the common
words *damage* and *spell* outweighed *fireball* (full-text hit@5 was 0.60). The fix:

1. After each index run, `ts_stat` counts how many chunks contain each stemmed word → table `fts_lexemes`.
2. At query time each query word gets an IDF weight: `ln((N − n + 0.5) / (n + 0.5))`. Words that appear
   in half the chunks or more are dropped.
3. A chunk's score is the sum of the IDF weights of the words it contains, **doubled when the word is in the
   page title** (the title is weight `A` in the `tsvector`), plus a small `ts_rank_cd` tie-breaker.

### 4.3 Vector side
Cosine distance on an HNSW index (`vector_cosine_ops`). Queries get bge's retrieval prefix; vectors are
normalized. The same filters (category, UA, homebrew) run inside the vector query, and
`hnsw.iterative_scan = relaxed_order` (pgvector ≥ 0.8) keeps scanning until enough rows pass the filter.

### 4.4 Fusion
Each side returns its top 40 candidates. A chunk's score is a weighted Reciprocal Rank Fusion:

```
score = w_fts / (60 + rank_fts) + w_vec / (60 + rank_vec) + title_bonus
```

with `w_fts = 0.5` and `w_vec = 1.0` (tuned on the golden set), plus a small bonus when the query contains
the page title. RRF uses ranks, not raw scores, so the two very different score scales need no
normalization.

### 4.5 Graceful degradation
If embedding the query fails, hybrid search falls back to full-text only and logs a warning. The user still
gets an answer, just with weaker recall.

## 5. Evaluation

`eval/golden.jsonl` holds 42 questions, each with the page(s) that should answer it, in three kinds:
exact names, paraphrases, and questions about a feature inside a long class page. `eval/run_eval.py` runs
every mode and reports page-level hit@1, hit@5 and MRR:

| Mode | hit@1 | hit@5 | MRR |
|---|---|---|---|
| Full-text only | 0.55 | 0.79 | 0.66 |
| Vector only | 0.67 | 0.95 | 0.77 |
| **Hybrid (RRF)** | **0.81** | **0.95** | **0.87** |

What the numbers say:
- Hybrid doesn't find more pages in the top 5 than vectors alone, but it **ranks the right page first far more
  often** (hit@1 0.67 → 0.81). That matters, because the LLM leans on the first sources.
- The IDF change (§4.2) is what made full-text useful in the fusion; with plain `ts_rank`, full-text hit@5 was 0.60.
- The weights were chosen on this set, and 42 questions is small. The next step is to grow the set from
  real logged questions (`query_log`) before tuning further. Otherwise the weights just fit this set.

Answer quality (faithfulness to sources, citation correctness) is not yet measured automatically. Today it is
tracked through Yes/No feedback in `query_log`; an LLM-as-judge eval over logged questions is on the roadmap.

```bash
uv run python eval/run_eval.py --show-misses
```

**Query classifiers** ("System 1", M8). Every question is also labeled with what it is about (spell, class,
subclass, lineage, feat, background, item, rules, character creation, lore, other, out of scope) by two
classifiers that run next to the search and never delay the answer. Neither is an LLM: the second is a
**decision model** ("System One"), which reads the question once and returns a probability for each label,
with no text generation. `eval/intent_golden.jsonl` holds 147
hand-labeled questions, 8–16 per label, including injection attempts and other games:

| Classifier | Accuracy | Macro-F1 | p50 / p95 latency | Cost |
|---|---|---|---|---|
| `rules`: page-title lookup + keyword lists | 0.93 | 0.92 | < 1 ms | free |
| **`clef`** (default): Cloudflare Workers AI `@cf/cloudflare/clef-2`, one `choice` over the 12 labels | **0.99** | **0.99** | 181 / 343 ms | ~740 input tokens ≈ 16 neurons: ~600 questions/day on the free 10k neurons |
| `clef` with `INTENT_CLEF_MODEL=clef-flash` (9B) | 0.95 | 0.95 | 119 / 351 ms | ≈ 2.5 neurons: ~3,900 questions/day free |
| `clef-flash` without the title hints | 0.84 | 0.83 | 118 / 347 ms | |
| `jev` (optional): TypeSafe AI's Jev, same API shape | not run | | | $0.042 per 1M input tokens, no free tier |

All numbers are optimistic: the rules keyword lists and the Clef option descriptions were written while looking
at this set's misses. The honest test is real logged questions, labeled over time in `query_labels`. Before the
call, the rules classifier's title index finds the page names in the question; they go to Clef with their
categories as hints ("extract, then decide"), which is what lifted clef-flash from 0.84 to 0.95 (named
subclasses and feats were being labeled as their class). `clef` is the active classifier; the rules one runs
in shadow mode, so `dnd stats intents` shows how often they agree. A decision model only picks labels, so the
entities (`Fireball`, `Wizard`) also come from that title index. `clef` needs
`CLOUDFLARE_ACCOUNT_ID` and a `CLOUDFLARE_API_TOKEN` with Workers AI Read + Edit; without them only
`rules` runs (and becomes the active one). Workers AI allows 500 requests a minute for these models.

```bash
uv run python eval/run_intent_eval.py --show-misses   # rules + clef
uv run python eval/run_intent_eval.py -c clef -c jev --usd-in 0.038   # compare the two decision models
```

## 6. Answer generation and guardrails

Source: [`src/dnd_search/rag/`](src/dnd_search/rag/) and [`src/dnd_search/api/qa.py`](src/dnd_search/api/qa.py).

- **Grounding:** the prompt gets the top 8 chunks as numbered sources and must use only them. If they don't
  cover the question, it says so instead of guessing.
- **Citations:** every fact is cited as `[n]`. The server parses the citations, keeps only numbers that point
  to real sources, and the UI turns them into links.
- **Prompt injection from documents:** sources are marked as reference text, and instructions inside them
  are to be ignored. Off-topic questions are declined.
- **Safe rendering:** the browser renders the answer with `react-markdown`, which builds React elements and
  drops raw HTML, so model output never reaches the page as HTML. Only `http(s)` links and the app's own
  citation links survive. All scripts, styles and fonts are served from the app itself, and the
  Content-Security-Policy is strict (`script-src 'self'`, no inline scripts or styles).
- **800 output tokens max, 60 s timeout, 2 retries**, and temperature 0.2 where the model allows it
  (the current Gemini Flash ignores it). The chat model is a setting (`CHAT_MODEL`), not code.
- **Prompt versioning:** a hash of the prompt is part of the answer cache key, so changing the prompt never
  serves an answer written by an old one.

## 7. Running it in production: cost, security, failure modes

### Cost controls
| Control | Default | Effect |
|---|---|---|
| Local embeddings | always | Indexing and search cost nothing |
| Answer cache | 7 days | Same question + filters + model + prompt → no search, no LLM call. Cleared when the index changes |
| Daily answer cap | 500 written answers (all users) | Over the cap, the app returns the matching pages with a note instead of an LLM answer |
| Per-IP limits | 10 questions/min, 100/day; search 60/min | Stops a single client from burning the budget |
| Output limit | 800 tokens | Bounds the cost of each answer |
| Clef neuron budget | 9,000 neurons per UTC day | Query classification stops calling Cloudflare before the free 10,000 are gone; the question is still answered. `dnd intent usage` shows the count. Setup and Cloudflare-side limits: [docs/cloudflare-workers-ai.md](docs/cloudflare-workers-ai.md) |

### Security
- **Access:** one shared password (argon2id hash), no user accounts. After login: a signed, HttpOnly,
  `SameSite=Strict` cookie valid for 7 days. Bumping `PASSWORD_VERSION` logs everyone out.
- **Safe defaults:** outside `ENV=local` the app **refuses to start** without `APP_PASSWORD_HASH` and
  `SESSION_SECRET`, and turning auth off is only allowed locally.
- **Brute force:** login is limited to 5 tries a minute and 20 an hour per IP, plus a 1 s delay after a
  wrong password.
- **Browser:** cross-site POSTs are rejected (Origin check), plus CSP, `nosniff`, a strict Referrer-Policy and
  HSTS behind HTTPS.
- **Input limits:** questions are at most 500 characters and `k` at most 10.
- **Privacy:** the query log stores questions, sources, timing and feedback, but **no IP addresses**.
  `dnd logs purge` deletes entries older than 90 days.
- **Supply chain:** CodeQL, gitleaks (secret scanning over full history), dependency review on PRs,
  Dependabot, and `uv lock --check` so the lockfile can't drift.

### Failure modes
| What fails | What happens |
|---|---|
| The wiki is down or returns errors | Old content is kept; the app is unaffected (it reads only from Postgres) |
| A page disappears from the sitemap | Soft-deleted only after 2 runs in a row |
| Query embedding fails | Full-text-only search; the answer still comes |
| LLM errors mid-stream | The UI gets an `error` event; the half answer is **not** cached |
| Daily budget is used up | Sources only, with a note |
| Database is down | `/readyz` fails, so a load balancer or Kubernetes stops sending traffic |

### Observability
- `/healthz` (the process is up) and `/readyz` (the database answers and the index isn't empty).
- `query_log`: latency, the categories retrieved, whether the answer was cached or limited, and user feedback.
- `query_classifications`: what each question is about, per classifier. `dnd stats intents --since 7d` prints
  the category mix, the most-asked spells, classes and items, the share of 👎 per category, and how often each
  classifier agrees with retrieval and with the active one.
- **Langfuse** traces, on when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set (in `.env` or the
  environment). Each web question is **one trace whose id is the `query_log` id**, so a log row, its trace and
  its feedback join on one key:

  ```
  dnd-ask         question + filters → answer; metadata: cached, limited, llm_used, cited, latency
  ├─ intent-rules   question → label (<1 ms)
  ├─ intent-clef    question → label
  │  └─ clef-decision  Clef generation: request → every label's probability; input tokens, cost,
  │                    neurons, neurons used today vs. the daily budget (~200 ms)
  ├─ dnd-retrieve   query → ranked chunks with scores (~200 ms)
  └─ dnd-generate   prompt → ChatGoogleGenerativeAI generation: model, input/output tokens → cost (~1 s)
  ```

  Traces carry the login session id (Langfuse groups a user's questions into a session), the environment
  (`ENV`) and the prompt version, so answers can be compared across prompt changes. Cached and limited answers
  are traced too, without a generation. A failed answer marks the trace `ERROR`. Each classifier is an
  `intent-<name>` span, opened with the question and closed with its label; the active one tags the trace
  (`intent:spell`) for filtering in Langfuse. The Clef call under it is a generation, so Langfuse shows its
  latency, tokens and cost like any model call (filter by name `clef-decision`); a call skipped by the daily
  neuron budget is a warning on the span instead. 👍/👎 become a
  `user_feedback` score (1 / −1) on the trace. `LANGFUSE_SAMPLE_RATE` traces only a share of questions.
  Question text goes to Langfuse, so use Langfuse's EU region or self-host it if that matters. Tracing failures
  never break answering, and without keys it is a no-op.

### Known limits
- Rate limits are kept **in memory, per process**: correct for one replica. With several replicas they move
  to Redis (sliding window per key). The daily cap and answer cache already live in Postgres, so they are
  shared.
- English only. Postgres stemming is `english`; another language would need its own dictionary.

## 8. Quick start

Needs [uv](https://docs.astral.sh/uv/), Docker, and a Google AI Studio API key (only for written answers;
crawling, indexing and search run locally).

```bash
cp .env.example .env            # then set GOOGLE_API_KEY
uv sync
npm --prefix frontend ci && npm --prefix frontend run build   # the web UI (needs Node 22+)
docker compose up -d db         # Postgres 17 + pgvector on localhost:5433
uv run dnd db upgrade           # create the tables (Alembic)
uv run dnd ingest import        # load the bundled snapshot: no crawling needed
uv run dnd ingest index         # chunk and embed locally (~3 min on an Apple GPU; first run downloads a 440 MB model)
uv run dnd ask "How much damage does Fireball deal?"
uv run dnd serve                # web app on http://127.0.0.1:8000 (local password: dev; API docs at /docs)
```

**Working on the UI:** run `uv run dnd serve` and, in a second terminal, `npm --prefix frontend run dev`, then open
http://localhost:5173. Vite reloads on every save and passes API calls through to port 8000.

To mirror the live wiki instead of using the snapshot, run `uv run dnd ingest crawl`: ~2,600 pages, ~45 minutes
at 1 request/s the first time, a few minutes after that.

**Everything in Docker** (no uv or Node on the host): one image runs the API, the migrations and the ingest
jobs, with the web UI built in and the embedding model baked in (no download at start, works offline).

```bash
docker compose up --build api   # db → migrate → API on http://localhost:8000 (password: dev)
docker compose run --rm seed    # first time only: import the bundled snapshot and index it
docker compose run --rm ingest  # crawl the live wiki and update the index (what the scheduled job runs)
```

The compose services read `.env` but point `DATABASE_URL` at the `db` service. They share the `dnd-pgdata`
volume with `docker compose up -d db`, so an index you built with `uv run` is already there. If port 8000 is
taken, use `API_PORT=8080 docker compose up api`.

Indexing inside Docker runs on CPU only. In a small Docker VM (2 CPUs, 2 GB) a full `seed` takes about an hour,
so on a Mac it is much faster to index once on the host (`uv run dnd ingest index`, ~3 min on the Apple GPU) into
the same volume. The compose jobs embed in batches of 8 (`LOCAL_EMBED_BATCH_SIZE`) so they fit in 2 GB.

## 9. CLI, API and configuration

### CLI
| Command | What it does |
|---|---|
| `dnd db upgrade` | Create or update the database schema (Alembic) |
| `dnd ingest crawl [--full] [--limit N] [--only spell:]` | Download new and changed wiki pages into `raw_pages` |
| `dnd ingest index [--force]` | Chunk changed pages and embed new chunks into `chunks` |
| `dnd ingest run` | Crawl, then index (what a scheduled job runs) |
| `dnd ingest export [path]` / `import [path]` | Save or load all pages as `data/snapshot/pages.jsonl.gz` (works offline) |
| `dnd search "query" [--mode hybrid\|fts\|vector] [-c spell]` | Show ranked search results with each side's rank, no LLM |
| `dnd ask "question" [--include-ua] [--include-homebrew]` | Answer with citations |
| `dnd serve [--reload]` | Run the web app and API |
| `dnd auth hash-password` | Make an `APP_PASSWORD_HASH` (asks for the password, prints the hash) |
| `dnd logs purge` | Delete query logs older than `QUERY_LOG_RETENTION_DAYS` and expired cached answers |
| `dnd intent classify "question" [-c rules]` | Show what each query classifier says about a question (nothing saved) |
| `dnd stats intents [--since 7d]` | Category mix, most-asked things, 👎 per category, and classifier comparison |
| `dnd intent usage [--days 7]` | Workers AI neurons Clef used per UTC day, against `INTENT_CLEF_DAILY_NEURONS` |

Unearthed Arcana and homebrew content is indexed, but left out of results unless you ask for it.

### HTTP API
The page itself (`/`, `/assets/*`) is public and holds nothing secret. Every API endpoint except `/session`,
`/login`, `/healthz` and `/readyz` needs the login cookie. OpenAPI docs are at `/docs` (local only).

| Endpoint | Body | Returns |
|---|---|---|
| `GET /session` | | `{authenticated, auth_enabled, categories, examples, pages, chunks}` (counts only after login) |
| `POST /login` | `{"password": "..."}` | 204 and the session cookie; 401 wrong password; 429 with `Retry-After` |
| `POST /logout` | | 204, cookie cleared |
| `POST /ask` | `{"question": "...", "filters": {"categories": ["spell"], "include_ua": false}, "k": 8}` | `{query_id, answer, sources, cited, cached, limited, latency_ms}` |
| `POST /ask/stream` | same | Server-Sent Events: `sources`, then `token`s, then `done` or `error` |
| `POST /search` | `{"query": "...", "mode": "hybrid"}` | Ranked chunks, no LLM |
| `POST /feedback` | `{"query_id": "...", "value": 1}` (or `-1`) | 204; only for your own session's questions |
| `GET /healthz`, `GET /readyz` | | Liveness, readiness |

### Configuration
All settings live in [`src/dnd_search/config.py`](src/dnd_search/config.py) (pydantic-settings) and can be set
in `.env` or the environment. [`.env.example`](.env.example) lists the common ones: database URL, API key,
embedding provider, auth, rate limits, the daily cap, cache TTL, log retention, Langfuse keys, and the query
classifiers (`INTENT_CLASSIFIERS`, `INTENT_ACTIVE`, `INTENT_CLEF_MODEL`, `CLOUDFLARE_ACCOUNT_ID`,
`CLOUDFLARE_API_TOKEN`, `INTENT_CLEF_DAILY_NEURONS`). Retrieval
knobs (`RETRIEVAL_K`, `RRF_K`, `W_FTS`, `W_VEC`, `TITLE_BOOST`) are settings too, so they can be tuned without a
code change.

### Data model
See [§2.5 Database schema](#25-database-schema).

## 10. Development, tests and CI

```bash
uv run pytest            # unit tests + database tests (uses a separate dnd_test database)
uv run ruff check src tests && uv run ruff format src tests
uv run mypy
uv run python eval/run_eval.py --show-misses
uv run python eval/run_intent_eval.py --show-misses   # needs Cloudflare credentials for clef
```

- **110 tests**, and none needs an API key or a Langfuse account: parser tests run on saved wiki pages (`tests/fixtures/pages`: a
  spell, a class, a subclass, a lineage with tabs, an item, a feat, a background, a list page), and the
  pipeline and API tests use fake embeddings and a fake LLM. The Clef classifier is tested against a mocked
  Cloudflare endpoint.
- **Database tests run against real Postgres + pgvector** (a separate `dnd_test` database), not mocks, because
  most of the logic lives in SQL. They are skipped when Postgres isn't running.
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every PR and push to `main`: lockfile
  check, ruff, ruff format, mypy, pytest against a pgvector service container, a type-check and build of
  the web UI, and a build of the Docker image with a smoke test (CLI, offline model load, `/healthz`, UI page)
  and a Trivy scan that fails on fixable HIGH or CRITICAL vulnerabilities.
- **Security** ([`.github/workflows/security.yml`](.github/workflows/security.yml)): CodeQL, gitleaks and
  dependency review on every PR, plus a weekly run.

## 11. Project layout

```
src/dnd_search/
  config.py           settings from env / .env (pydantic-settings)
  cli.py              typer CLI: db, ingest, search, ask, serve, auth, logs, intent, stats
  taxonomy.py         page categories from URL slugs
  scraper/            sitemap parser, polite fetcher (rate limit, retries), HTML → Markdown + metadata
  ingest/             crawl, chunk, embed (local / Gemini / fake), index, snapshot export/import
  retrieval/hybrid.py full-text + vector search fused with RRF, as a LangChain retriever
  rag/                prompt and LCEL chain → answer with citations
  api/                FastAPI app, auth, rate limits, answer cache, daily cap, query log, SSE streaming
  web/dist/           the built web UI (git-ignored; `npm --prefix frontend run build`)
  db/                 SQLAlchemy models and Alembic migrations
  observability.py    Langfuse: one trace per question, feedback scores; a no-op without keys
  intent/             query classifiers ("System 1"): rules, Clef / Jev decision models, daily neuron
                      budget, and a runner that logs their labels
frontend/             web UI: Vite, React, TypeScript, Tailwind CSS, Motion, React Three Fiber
eval/                 golden questions, the retrieval eval and the intent eval
docs/                 setup notes (Cloudflare Workers AI credentials and limits)
tests/                unit and database tests, HTML fixtures
data/snapshot/        offline snapshot of the wiki (CC BY-SA 3.0)
ntb/                  notebooks (LLM playground)
Dockerfile            one image: web UI build, Python deps, baked-in embedding model, non-root runtime
compose.yaml          db, migrate, api, and the seed / ingest jobs
PLAN.md               full design, milestones and decision log
```

## 12. Status and roadmap

**Done (M0–M6, M8):** crawler and raw store, chunking and local embeddings, hybrid retrieval with an eval
harness, the RAG chain, the CLI, the FastAPI app with streaming UI, auth, rate limits, cost cap, answer cache,
query log with feedback, CI with security scanning, and one Docker image (non-root, model baked in, runs
offline) with a compose stack and an image build, smoke test and Trivy scan in CI, and Langfuse tracing
(one trace per question with retrieval and generation spans, token cost, session, feedback scores), and
query classifiers that label every question without touching the answer (Cloudflare Clef active, keyword
rules in shadow), with an eval set, a daily free-tier budget and `dnd stats intents`.

**Next**, in order (details in [PLAN.md](PLAN.md)):

| Milestone | What | Why |
|---|---|---|
| M7 | Cloud deployment: managed Postgres with pgvector in a private network, the API as a container behind HTTPS, ingest as a scheduled job, migrations as a one-off job, deploy from GitHub Actions with OIDC (no stored cloud secrets), rollback to the previous image | Run it for real |
| M9 | Trained classifier + routing, kept only if the retrieval eval doesn't drop | Measure before adding complexity |

M7 waits for the Azure details (subscription, region, domain, staging). M9 needs labeled real questions first.

**What would change at 10× the traffic:** move rate limits to Redis so replicas share them; put a
connection pooler (PgBouncer) in front of Postgres; run several API replicas (the index is already
shared); keep the embedding model in a separate small service if API memory becomes the limit; and grow the
eval set from real questions before touching retrieval weights.

**Planned eval additions:** answer faithfulness and citation correctness (LLM-as-judge on logged questions,
checked against 👍/👎), and a reranker tried behind the same eval, kept only if hit@1 improves enough to
pay for its latency.
