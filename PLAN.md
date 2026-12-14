# D&D Quick Search: Implementation Plan

A RAG app over the D&D 5e rules on <https://dnd5e.wikidot.com/>. It is built on LangChain and uses hybrid search (keyword + vector). The wiki is mirrored into our own database on a schedule, so the app keeps working when the wiki is down. Later: Langfuse tracing, Docker image, Kubernetes deployment.

---

## 1. What we know about the source

Checked on 2026-12-03:

| Fact | Value | What it means for us |
|---|---|---|
| Page list | `sitemap.xml` is an index; `sitemap_page_1.xml` lists **2,666 pages**, each with a `<lastmod>` | We can find pages without crawling links, and re-fetch only pages whose `lastmod` changed |
| Mix | wondrous-items 963, spell 575, lineage 274, feat 201, background 102, class/subclass pages (`wizard:evocation` …), ~113 root pages (`/wizard`, `/armor`, `/spells` …) | The corpus is small. A full crawl at 1 req/s takes ~45 min; a weekly diff is a few minutes |
| Content container | `div#page-content` (confirmed on `spell:fireball`) | Parse only this element, which drops the nav and footer |
| Structure | Spells: a source line, a school/level line, a bold stat block, a description, a spell-list line. Classes: big progression tables plus `###` sections | Parse by page type, keep tables whole, chunk by heading |
| robots.txt | No crawl-delay; disallows only paginated `/p/` thread URLs | Crawling is allowed. We still throttle (1 req/s) and send an honest User-Agent |
| License | CC BY-SA 3.0 (the footer) | Keep the source URL on every chunk and cite it in answers. If the repo or data dump is public, attribute the source and share it under the same license |
| Noise | `-ua` (Unearthed Arcana) pages, homebrew classes, a link to the 2024 rules wiki | Tag these in metadata and leave them out of search by default |

---

## 2. Architecture

```
          ┌──────────────── ingest (CLI / K8s CronJob) ────────────────┐
sitemap → │ crawl (diff by lastmod) → parse → normalize to Markdown    │
          │        → raw_pages table (+ optional JSONL snapshot)       │
          │        → chunk (page-type aware) → embed → chunks table    │
          └─────────────────────────────────────────────────────────────┘
                                    │
                         PostgreSQL 17 + pgvector
             (raw pages, chunks, tsvector FTS index, HNSW vector index)
                                    │
          ┌──────────────── api (FastAPI, K8s Deployment) ──────────────┐
 user  →  │ /ask → System 1 intent classifier (parallel, see §14)       │
          │      → HybridRetriever (BM25-ish FTS + vector, RRF fusion)  │
          │      → (optional rerank) → prompt + citations → Gemini LLM  │
          │ /search → retrieval only    /healthz /readyz                │
          │ GET / → simple web UI (§7.1), streams from /ask/stream      │
          └──────────── LangChain callbacks → Langfuse (phase 2) ───────┘
```

### Key decisions and why

1. **PostgreSQL + pgvector holds both raw data and the index.**
   - Hybrid search runs in **one SQL query**: `tsvector` full-text ranking plus pgvector cosine distance, fused with Reciprocal Rank Fusion (RRF). There is no second search service to run in Kubernetes.
   - Raw HTML/Markdown sits next to the chunks, so we can **re-chunk or re-embed without re-crawling**. This is the offline copy you asked for.
   - Many API pods share one index. An in-memory `BM25Retriever` would have to be rebuilt in every pod.
   - Locally it runs as `docker compose up db`. In K8s it runs through the CloudNativePG operator or a managed Postgres.
   - *Rejected options:* Chroma/FAISS plus in-memory BM25 is quick to start but awkward in K8s and offers no real sparse search. Qdrant plus sparse vectors works well but is one more service to run for 2.7k pages.
2. **Optional repo snapshot.** `dnd ingest export` writes `data/snapshot/pages.jsonl.gz` (~10–20 MB). It can be committed to git, or uploaded as a release asset, so a fresh database can be seeded with `dnd ingest import` and **no network access**. This covers "keep it in my repository".
3. **LangChain is used where it helps:** `init_chat_model` for Gemini (already in your notebook), `GoogleGenerativeAIEmbeddings`, a custom `BaseRetriever` subclass for hybrid search, LCEL for the chain, and callbacks for Langfuse. The SQL is ours, so we control the fusion logic.
4. **Embeddings: local `BAAI/bge-base-en-v1.5` (768 dimensions) via `sentence-transformers`** (decided 2026-12-03). No API key, quota or cost for indexing or queries; runs on the Apple GPU locally and on CPU in the container. Queries get bge's retrieval instruction prefix; vectors are normalized. Gemini `gemini-embedding-001` (768 via `output_dimensionality`) stays available as `EMBED_PROVIDER=google`. The model name and dimension are stored per chunk (`embed_model`), so switching models re-embeds automatically on the next index run; a model with another dimension needs a migration of the `vector(768)` column.
5. **One Docker image, two entrypoints:** `dnd serve` (API) and `dnd ingest run` (CronJob).

---

## 3. Project layout

> **Implementation notes (M0–M4, 2026-12-03):**
> - Gemini **free tier** limits embeddings to 100 requests/min and **1,000/day**, and each chunk is one request, far too few for the whole wiki. So embeddings now run **locally** (decision 4 in §2). `EMBED_REQUESTS_PER_MINUTE` still paces the optional Gemini provider.
> - **Search quality** (eval/golden.jsonl, 42 questions, page level): full-text alone hit@5 0.60 with plain `ts_rank`, so keyword ranking now weights query words by rarity (BM25-style IDF from a `fts_lexemes` table, refreshed after each index run; title matches count double). With `W_FTS=0.5`: **hybrid hit@1 0.81, hit@5 0.95, MRR 0.87**, vs. vector-only 0.67 / 0.95 / 0.77 and full-text-only 0.55 / 0.79 / 0.66. M3 acceptance met. The set is small, so grow it before tuning further.
> - **Docker (M5):** PyTorch comes from the CPU-only index on Linux (`[tool.uv.sources]` in `pyproject.toml`), avoiding ~3 GB of CUDA libraries. Bake the bge model into the image at build time (or mount a Hugging Face cache volume) so pods don't download 440 MB at start; give the API pod ~1.5 GiB of memory.
> - `gemini-2.5-flash` is now served by a newer model on the Gemini API; the chat model is a setting (`CHAT_MODEL`).
> - The wiki has no general rules pages (conditions, combat, grappling). It covers spells, classes, subclasses, lineages, feats, backgrounds, items and some optional rules, so the golden set (§8) is built from those.
>
> **Implementation notes (M4b, 2026-12-03):**
> - The answer Markdown was first rendered by a small custom renderer in vanilla JS; since the UI rewrite (§7.1) it is `react-markdown`, which never emits raw HTML.
> - Rate limits use a small **in-memory sliding-window limiter** (`api/limits.py`) instead of `slowapi`; streaming uses plain `StreamingResponse` instead of `sse-starlette`. Both are per process: move limits to Redis before running several replicas.
> - With `ENV=local` and no `APP_PASSWORD_HASH`, the password is `dev` and the session secret is random per process. Outside local, a missing hash or secret stops the app at start.
> - The daily budget cap is a count of LLM-written answers in `query_log` (`DAILY_LLM_ANSWERS`, default 500); over it, the app returns sources with a note. The answer cache key includes the prompt version, so prompt changes never serve old answers.

```
dnd-quick-search/
├── pyproject.toml            # uv, src layout, [project.scripts] dnd = "dnd_search.cli:app"
├── src/dnd_search/
│   ├── config.py             # pydantic-settings: DB URL, API keys, model names, crawl rate
│   ├── cli.py                # typer: ingest {crawl,index,run,export,import}, search, ask, serve
│   ├── db/
│   │   ├── models.py         # SQLAlchemy 2.0 tables
│   │   ├── session.py
│   │   └── migrations/       # alembic (extension, tables, indexes)
│   ├── scraper/
│   │   ├── sitemap.py        # parse sitemap index → [(url, lastmod)]
│   │   ├── fetch.py          # httpx, rate limit, retries/backoff, UA
│   │   └── parse.py          # #page-content → clean Markdown + metadata, per page type
│   ├── ingest/
│   │   ├── chunk.py          # page-type aware chunking
│   │   ├── embed.py          # batched embeddings, retry on 429
│   │   └── pipeline.py       # crawl → parse → chunk → embed, incremental + idempotent
│   ├── retrieval/
│   │   ├── hybrid.py         # HybridRetriever(BaseRetriever): one SQL query, RRF
│   │   └── filters.py        # category / exclude_ua / exclude_homebrew / source book
│   ├── rag/
│   │   ├── prompts.py
│   │   └── chain.py          # LCEL: retrieve → format context → LLM → answer + citations
│   ├── observability.py      # Langfuse callback handler, a no-op when keys are unset
│   ├── api/
│   │   ├── main.py           # FastAPI app: /, /ask, /ask/stream, /search, /feedback, /healthz, /readyz
│   │   ├── auth.py           # shared password: login/logout, signed cookie, require_session (§7.2)
│   │   ├── limits.py         # rate limits, budget cap, answer cache (§7.2)
│   │   └── schemas.py
│   └── web/dist/             # the built web UI from frontend/ (git-ignored) (§7.1)
├── tests/                    # unit tests (parser fixtures, chunker) + DB tests against a separate `dnd_test` database (CI: Postgres service container)
├── eval/
│   ├── golden.jsonl          # 30–50 questions → expected page URL(s)
│   └── run_eval.py           # hit@k / MRR for fts vs vector vs hybrid
├── ntb/                      # your existing notebooks (playground)
├── compose.yaml              # db (pgvector/pgvector:pg17, host port 5433) + api (+ langfuse later)
├── docker/
│   └── Dockerfile
├── deploy/k8s/
│   ├── base/                 # kustomize: api Deployment/Service/Ingress, ingest CronJob, migrate Job, ConfigMap
│   └── overlays/{dev,prod,azure}/   # azure: Workload Identity, Key Vault CSI, Gateway API (§11.1)
├── infra/azure/              # Bicep: AKS, Postgres Flexible Server, ACR, Key Vault, identity, Blob
└── .github/
    ├── workflows/            # ci, security, deploy, infra, eval, snapshot (§11.2)
    └── dependabot.yml
```

Dependencies to add: `langchain-google-genai`, `langchain-core`, `sqlalchemy[asyncio]`, `psycopg[binary]`, `pgvector`, `alembic`, `httpx`, `selectolax` (or `beautifulsoup4`+`lxml`), `markdownify`, `tenacity`, `pydantic-settings`, `typer`, `fastapi`, `uvicorn[standard]`, `jinja2`, `sse-starlette`, `slowapi`, `argon2-cffi`, `itsdangerous`, `python-multipart`. Dev: `pytest`, `ruff`, `mypy`.
Not needed for this plan: `openai`, `tiktoken`, `marimo`. Keep them as dev/notebook extras if you want them.

> ⚠️ `requires-python = ">=3.15"`: check that every wheel (psycopg, selectolax, tokenizers) exists for 3.15 before building the image. If one is missing, pin 3.14 in `.python-version` and the Dockerfile base.

---

## 4. Data model

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE raw_pages (
  url            text PRIMARY KEY,
  slug           text NOT NULL,          -- "spell:fireball"
  category       text NOT NULL,          -- spell | class | subclass | lineage | feat | background | item | rules | other
  title          text,
  html           text,                   -- #page-content only
  markdown       text,
  meta           jsonb DEFAULT '{}',     -- level, school, classes, source_book, is_ua, is_homebrew …
  content_hash   text,                   -- sha256(markdown)
  sitemap_lastmod timestamptz,
  fetched_at     timestamptz,
  last_seen_at   timestamptz,            -- last time it appeared in the sitemap
  deleted_at     timestamptz,            -- tombstone once missing from the sitemap
  status         text                    -- ok | http_error | parse_error
);

CREATE TABLE chunks (
  id             bigserial PRIMARY KEY,
  page_url       text REFERENCES raw_pages(url) ON DELETE CASCADE,
  ord            int NOT NULL,
  heading_path   text,                   -- "Wizard > Class Features > Arcane Recovery"
  content        text NOT NULL,          -- what the LLM sees (title + heading prefix + body)
  meta           jsonb,                  -- copied from the page + chunk-level extras
  tsv            tsvector GENERATED ALWAYS AS (
                   setweight(to_tsvector('english', coalesce(meta->>'title','')), 'A') ||
                   setweight(to_tsvector('english', coalesce(heading_path,'')), 'B') ||
                   setweight(to_tsvector('english', content), 'C')) STORED,
  embedding      vector(768),
  embed_model    text,
  content_hash   text,
  UNIQUE (page_url, ord)
);
CREATE INDEX ON chunks USING gin (tsv);
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON chunks USING gin (meta jsonb_path_ops);

CREATE TABLE ingest_runs (id bigserial PRIMARY KEY, started_at timestamptz, finished_at timestamptz,
  pages_seen int, pages_fetched int, pages_changed int, pages_deleted int, chunks_embedded int, errors jsonb);

-- From M4b: one row per user question (needed for 👍/👎 feedback and the answer cache)
CREATE TABLE query_log (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),   -- returned to the UI as query_id
  ts              timestamptz NOT NULL DEFAULT now(),
  session_id      text,                 -- from the login cookie (§7.2)
  query           text NOT NULL,        -- no IP stored; 90-day retention (§7.2)
  filters         jsonb,
  trace_id        text,                 -- Langfuse trace link
  retrieved       jsonb,                -- [{url, category, score}] of the top-k chunks
  retrieved_categories text[],
  answered        boolean,              -- false = refused, budget cap or error
  cached          boolean,
  latency_ms      int,
  feedback        smallint              -- 👍 1 / 👎 -1
);
CREATE INDEX ON query_log (ts);
```

### 4.1 Planned extension: query classifications (§14)

Later, every user query will also be saved with **the category each decision ("System 1") model gave it**. The schema is set up so this is an **additive migration**: new tables only, and `query_log` doesn't change.

```sql
-- One row per (query × classifier run). Shadow-mode classifiers each add their own row.
CREATE TABLE query_classifications (
  id              bigserial PRIMARY KEY,
  query_id        uuid NOT NULL REFERENCES query_log(id) ON DELETE CASCADE,
  classifier      text NOT NULL,        -- "rules", "clef", "jev", "embed_lr", …
  classifier_version text NOT NULL,     -- model name + prompt/model-file hash, e.g. "clef-flash@s1a2b3c4"
  is_active       boolean NOT NULL,     -- the one used for routing; others are shadow
  primary_category text NOT NULL,       -- same values as raw_pages.category (+ other, out_of_scope)
  secondary_categories text[] DEFAULT '{}',
  entities        text[] DEFAULT '{}',
  confidence      real,
  latency_ms      int,
  error           text,                 -- timeout / failure → primary_category = 'unknown'
  created_at      timestamptz NOT NULL DEFAULT now(),
  UNIQUE (query_id, classifier, classifier_version)
);
CREATE INDEX ON query_classifications (primary_category, created_at);
CREATE INDEX ON query_classifications (classifier, classifier_version);

-- Optional: human-checked labels, for evaluation and training classifier C/D
CREATE TABLE query_labels (
  query_id        uuid PRIMARY KEY REFERENCES query_log(id) ON DELETE CASCADE,
  primary_category text NOT NULL,
  secondary_categories text[] DEFAULT '{}',
  labeled_by      text,                 -- "human" or "llm_teacher"
  labeled_at      timestamptz DEFAULT now()
);
```

**Why separate tables instead of a JSON column on `query_log`:**
- Several classifiers (and versions) per query, without changing `query_log` each time a model is added.
- Classifying can happen **after** the answer (in the background or as a backfill: `dnd intent backfill --since 30d --classifier embed_lr`) and simply inserts rows.
- Simple SQL for the questions you care about: the most-asked categories, how they change over time, agreement between classifiers, and 👎 rate per category.
- One category list in code (`intent/schema.py`) is shared by the parser, the classifiers and a `CHECK` constraint, so labels can't drift.
- The 90-day retention delete on `query_log` cascades to classifications and labels. If you want long-term trends, a nightly job rolls up counts per day × category × classifier into `query_category_daily` before the delete.

---

## 5. Ingestion pipeline

### 5.1 Crawl (`dnd ingest crawl`)
1. Read the `sitemap.xml` index and fetch only `sitemap_page_*.xml`. Skip `thread`/`category` sitemaps, which hold forum posts.
2. For each `(url, lastmod)`: fetch the page if it is new, or if `lastmod > raw_pages.sitemap_lastmod`, or if `--full` is set.
3. Use `httpx.AsyncClient` with **concurrency 2 and ~1 req/s overall**, `tenacity` retries with exponential backoff on 429/5xx, a 20 s timeout, and the UA `dnd-quick-search/0.1 (+repo url)`.
4. **Never overwrite good data with bad.** On an HTTP error or empty `#page-content`, set `status` and keep the old `html`/`markdown`. This keeps the app working through wiki outages.
5. Pages that drop out of the sitemap: set `last_seen_at`. Set `deleted_at` (a soft delete) only after 2 runs in a row where the page is missing.
6. Skip by rule: `/forum`, `/system:*`, `/nav:*`, `/admin:*`, `/search:*`, and anything robots.txt disallows.

### 5.2 Parse (`scraper/parse.py`)
- Keep `div#page-content` and drop `.yui-nav`, edit/print buttons, and footnotes chrome.
- **Tabs:** wikidot `yui-navset` tabs (used on some lineage and item pages) become `### <tab name>` sections, so no tab is lost.
- Turn HTML into Markdown with `markdownify`, keeping tables as Markdown tables.
- Pull metadata for each page type:
  - **spell:** `source_book`, `level`, `school`, `ritual`, `casting_time`, `range`, `components`, `duration`, `concentration`, `classes[]` (from the "Spell Lists." line)
  - **class/subclass:** `class`, `subclass`, `source_book`
  - **item:** `rarity`, `type`, `attunement`
  - **all:** `is_ua` (the slug ends in `-ua` or the source says "Unearthed Arcana"), `is_homebrew` (a fixed list of homebrew slugs, e.g. `blood-hunter`, `mystic`, plus a "homebrew" source string)
- **Tests:** save ~10 HTML fixtures (spell, class, subclass, lineage with tabs, item, feat, background, rules page) and snapshot-test the parser output.

### 5.3 Chunk (`ingest/chunk.py`)

| Page type | Strategy |
|---|---|
| spell, feat, background, small item | **One chunk = the whole page.** These pages are short; splitting them hurts recall |
| class / subclass / lineage / rules pages | `MarkdownHeaderTextSplitter` on `#/##/###`, then `RecursiveCharacterTextSplitter` (≈1,200 chars, 150 overlap) only when a section is too long |
| tables | Never split a table in the middle. A very large table (class progression) becomes its own chunk, with the header row repeated if it has to be split by rows |

Each chunk's `content` starts with a context line: `"{title} — {heading_path}\n\n"`. This helps both full-text and vector search on short sections such as "Arcane Recovery".

### 5.4 Embed and upsert (`ingest/index`)
- Re-chunk only pages whose `content_hash` changed. Re-embed only chunks whose `content_hash` changed, or every chunk when `embed_model` changed.
- Embed in batches of 100, with retry on rate limits. In one transaction per page: delete the old chunks and insert the new ones.
- Write an `ingest_runs` row with counts and errors.

### 5.5 Schedule
- **Local:** `uv run dnd ingest run`, which does crawl then index.
- **K8s:** a `CronJob`, weekly (`0 4 * * 1`), `concurrencyPolicy: Forbid`, `backoffLimit: 2`, the same image with args `["ingest","run"]`.
- **First run:** `dnd ingest import data/snapshot/pages.jsonl.gz` if the snapshot exists, otherwise a full crawl (~45 min).

---

## 6. Hybrid retrieval

`HybridRetriever(BaseRetriever)` with `k=8`, `candidates=40`, `rrf_k=60`, and filters:

```sql
WITH q AS (SELECT websearch_to_tsquery('english', :query) AS tsq),
fts AS (
  SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, q.tsq) DESC) AS r
  FROM chunks, q
  WHERE tsv @@ q.tsq AND <filters>
  ORDER BY ts_rank_cd(tsv, q.tsq) DESC LIMIT :candidates),
vec AS (
  SELECT id, row_number() OVER (ORDER BY embedding <=> :qvec) AS r
  FROM chunks
  WHERE <filters>
  ORDER BY embedding <=> :qvec LIMIT :candidates)
SELECT c.*, coalesce(1.0/(:rrf_k + fts.r), 0) + coalesce(1.0/(:rrf_k + vec.r), 0) AS score
FROM chunks c
LEFT JOIN fts USING (id) LEFT JOIN vec USING (id)
WHERE fts.id IS NOT NULL OR vec.id IS NOT NULL
ORDER BY score DESC LIMIT :k;
```

**Why hybrid matters here:** D&D questions often contain exact names ("Fireball", "Sentinel feat", "Oath of Vengeance"). Full-text search finds those. Paraphrased questions ("can I attack someone who walks away from me") need the vector side.

Extras, in order of value:
1. **Filters:** `exclude_ua=true` and `exclude_homebrew=true` by default, plus `category` and `source_book`. Push them into both CTEs, and use `hnsw.iterative_scan` (pgvector ≥0.8) so filtered vector search still returns enough rows.
2. **Exact-title boost:** if the query contains a known page title (a trigram match on `title`), add a fixed bonus to that page's chunks.
3. **Weights:** `w_fts`, `w_vec` in config (start at 1.0/1.0) and tune them with the eval.
4. **Later:** a cross-encoder rerank on the top ~30 (e.g. `BAAI/bge-reranker-base` locally, or an API reranker), behind a flag.
5. **Later:** multi-query or HyDE for vague questions, also behind a flag.

---

## 7. RAG chain and API

**Chain (LCEL):** `question → HybridRetriever → format_docs (numbered [1]..[k] with title + URL) → prompt → init_chat_model("google_genai:gemini-2.5-flash", temperature=0.2) → answer`

**Prompt rules:**
- Answer only from the context, and cite as `[n]`.
- If the context does not cover the question, say so. Do not invent rules.
- Name the edition (5e 2014 wiki) when it matters.
- Keep the answer short; use tables and lists for stat blocks.

**FastAPI endpoints:**
- `POST /ask` `{question, filters?, k?}` → `{answer, citations:[{title,url,snippet}], latency_ms}`. Streaming is `/ask/stream` (§7.1).
- `POST /search` `{query, filters?, k?, mode: hybrid|fts|vector}` → ranked chunks. Use it for debugging and the eval.
- `GET /healthz` (process alive) and `GET /readyz` (DB reachable, `chunks` not empty).
- CLI mirrors: `dnd search "..."`, `dnd ask "..."`.
- `POST /ask/stream` (SSE) for the web UI, and `POST /feedback {query_id, value}` (§7.1).
- `GET /` serves the web UI (§7.1); `GET /session`, `POST /login` and `POST /logout` handle the shared password (§7.2). Every API route except `/session`, `/login`, `/healthz` and `/readyz` needs a valid session.

### 7.1 Web UI (super simple, behind a password)

> **Revised 2026-12-03:** the first version (Jinja templates + vanilla JS) worked but looked machine-made, so the UI was rewritten as a small React app in `frontend/`:
> - **Stack:** Vite + React + TypeScript, Tailwind CSS v4, Motion (`motion/react`), React Three Fiber for a 3D d20, `react-markdown` + `remark-gfm` for answers. Vite instead of Next.js: it is one screen behind a login, so server rendering and routing would go unused, and Next's static export needs inline scripts that the strict CSP refuses. GSAP/Lenis were left out: there is no long scrolling story to orchestrate, and Motion covers the transitions.
> - **Serving:** `npm run build` writes into `src/dnd_search/web/dist`; FastAPI serves `index.html` at `/` and hashed files at `/assets`. Same origin, so no CORS, and the CSP stays `script-src 'self'; style-src 'self'`. The login is now part of the app (`GET /session`, JSON `POST /login`).
> - **Design rules** (avoiding common "AI-generated UI" tells): no gradients, glass, glow or emoji; one accent colour (oxblood, ember in dark mode) on warm paper; three typefaces with distinct jobs (Cormorant Garamond display, Alegreya reading, Alegreya Sans controls); left-aligned, asymmetric layouts; rulebook details instead of cards (drop cap, stat-block tables, numbered sources like footnotes); short ease-out motion, and the die moves only when it means something (rolling during login and search, natural 20 or natural 1 as the result).
>
> The original plan below is kept for the record.

**Decision:** a single page served by the same FastAPI app. It uses plain HTML, a little vanilla JS and one CSS file, with **no build step, no Node and no extra container**. It ships in the same Docker image and on the same domain, so no CORS setup is needed.

*Rejected options:* Streamlit, Gradio and Chainlit each add a second service and look like a demo. React/Vite needs a build pipeline. marimo stays a local playground.

**What the page has:**

```
┌──────────────────────────────────────────────────────────┐
│  🐉 D&D 5e Rules Search                                   │
│  ┌──────────────────────────────────────────┐ ┌───────┐  │
│  │ Ask a rules question…                    │ │  Ask  │  │
│  └──────────────────────────────────────────┘ └───────┘  │
│  [All ▾ spell/class/feat/item/…]  ☐ include UA/homebrew │
│  Try: "How does grappling work?" · "What does Counterspell do?" │
│ ──────────────────────────────────────────────────────── │
│  Answer (streams in, Markdown rendered) …  [1] [2]        │
│  Sources: [1] Fireball – dnd5e.wikidot.com/spell:fireball │
│           [2] Wizard › Evocation – …                      │
│  Was this helpful?  👍  👎                                 │
│ ──────────────────────────────────────────────────────── │
│  Content from dnd5e.wikidot.com, CC BY-SA 3.0 · Not      │
│  affiliated with Wizards of the Coast · Privacy · Log out │
└──────────────────────────────────────────────────────────┘
```

- One input box, an optional category dropdown and a UA/homebrew checkbox (these map to the §6 filters), plus 3–4 example questions as clickable chips.
- **Streaming answer:** `POST /ask/stream` returns Server-Sent Events: `citations` first (shown right away), then `token` events, then `done {query_id}`. The client reads the stream with `fetch` and a `ReadableStream`.
- **Citations** are numbered links to the wiki page. `[n]` markers in the answer link to the matching source.
- **Feedback:** 👍/👎 calls `POST /feedback {query_id, value}` and fills `query_log.feedback` (§14.4).
- **Login first:** opening the app shows the password page (§7.2). After login the session id comes from the cookie and is used for Langfuse and `query_log` grouping.
- **States:** loading spinner, "no relevant rules found" (the LLM's refusal), a friendly error and "busy, try again" for HTTP 429.
- Mobile-friendly with one CSS file (system font, `max-width: 720px`) and light/dark through `prefers-color-scheme`.
- Footer with the **CC BY-SA attribution**, an "unofficial" note, a short privacy note (questions are logged anonymously to improve the app) and **Log out**.

**Files:**

```
src/dnd_search/web/
├── templates/
│   ├── login.html          # password form, rendered by GET /login
│   └── index.html          # the app, rendered by GET / (after login)
└── static/
    ├── app.js              # ~150 lines: submit, SSE stream, render, feedback
    ├── style.css
    └── vendor/             # marked.min.js + purify.min.js, pinned versions, committed (no CDN)
```

FastAPI serves `StaticFiles` at `/static` and `index.html` at `/`. The answer Markdown is rendered with **marked**, then sanitized with **DOMPurify** before being inserted. Never insert raw LLM output as HTML.

**Security headers** (middleware): `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'`, plus `X-Content-Type-Options: nosniff` and `Referrer-Policy: strict-origin-when-cross-origin`. Because the JS is vendored, no CDN exceptions are needed.

### 7.2 Access (shared password) and protection

#### Shared password login

Anyone with the URL sees only a **password page**. One shared password, given to the people you invite, unlocks the app. There are no user accounts.

```
┌──────────────────────────────────────┐
│  🐉 D&D 5e Rules Search               │
│                                      │
│  Password  [••••••••••••]  [ Enter ] │
│  (wrong password → "Try again")       │
└──────────────────────────────────────┘
```

**How it works:**
1. Every request without a valid session cookie is stopped. Pages (`GET /`) redirect to `/login`; API calls (`/ask*`, `/search`, `/feedback`) return `401`. Only `/login`, `/static/*`, `/healthz` and `/readyz` are open.
2. `POST /login` (a plain HTML form) checks the password against **`APP_PASSWORD_HASH`**, an argon2id hash (`argon2-cffi`). The plain password is never stored, in code, config or Key Vault.
3. On success the server sets a **signed session cookie** `dnd_session` (`itsdangerous`, signed with `SESSION_SECRET`): `HttpOnly`, `Secure`, `SameSite=Strict`, `Path=/`, valid for **7 days** (`SESSION_MAX_AGE`). It holds a random session id, the issue time and a `password_version`. Then it redirects to `/`.
4. The cookie is checked on each request by one FastAPI dependency (`require_session`). It's stateless, so it works across several API replicas with nothing stored in the database.
5. **Log out:** a link in the footer, `POST /logout`, clears the cookie.
6. **Changing the password:** generate a new hash with `dnd auth hash-password` (it prompts without echoing), put it in Key Vault and bump `PASSWORD_VERSION`. Every existing session is then logged out.
7. The session id from the cookie replaces the `localStorage` id, for grouping in Langfuse and `query_log`.

**Protecting the login itself:**
- Rate limit `POST /login`: 5/min and 20/hour per IP, plus a ~1 s delay on each failure. Failed attempts are logged (never the password), with an alert on spikes.
- CSRF: `SameSite=Strict` plus an `Origin` header check on every `POST`.
- HTTPS only (the gateway redirects HTTP); HSTS header.
- Login form has `autocomplete="current-password"`, so browsers and password managers can remember it.

**Local development:** `compose.yaml` uses a dev hash from `.env.example` (password `dev`). `AUTH_ENABLED=false` is allowed only when `ENV=local`; the app refuses to start with auth off in any other environment.

**Limits of a shared password:** you can't tell users apart or remove one person's access without changing the password for everyone. If that matters later, switch to per-user sign-in (Entra External ID or GitHub OAuth through OAuth2-proxy). The rest of the app stays the same.

#### Protection

The URL is public and the app uses **Gemini**, so every answer costs money. A shared password can leak, so these guards stay in the MVP:

| Guard | Setting (start values) |
|---|---|
| Input limits | Question ≤ 500 chars, `k` ≤ 10, filters checked against the allowed values |
| Rate limit per client IP | `slowapi`: 10/min and 100/day on `/ask*`, 60/min on `/search`. Read the real IP from `X-Forwarded-For` set by the gateway (trust only that hop). Use Redis-backed limits once there are several replicas (Azure Cache for Redis, or a small Redis in the cluster) |
| Global budget cap | A daily counter of LLM calls/tokens in Postgres. Above `DAILY_LLM_BUDGET`, `/ask` returns search results only with a "daily limit reached" note. This stops a surprise bill |
| Gemini side | Set the API key's quota/budget alert in Google Cloud. Use a separate key per environment |
| Answer cache | Cache answers for identical normalized questions + filters (Postgres table, TTL 7 days, cleared after re-ingest). Popular questions cost nothing after the first time |
| Prompt injection | The system prompt keeps the bot on D&D rules. Retrieved text is marked as data. `out_of_scope` short-circuit from §14 later. `max_output_tokens` ≈ 800 |
| Privacy | No accounts. One essential session cookie for the login, no tracking cookies. `query_log` stores the question text but not the IP (keep only a salted hash for rate-limit analysis); retention 90 days via a nightly delete. The privacy note in the footer says so |
| Ops | Langfuse cost dashboard and an alert when daily cost passes a threshold; Azure Monitor alerts on 5xx/429 rates |


---

## 8. Evaluation (small but essential)

- `eval/golden.jsonl`: 30–50 hand-written questions with the expected page(s). Mix exact names ("What does Counterspell do?"), paraphrases ("how do I stop an enemy's spell"), class features, conditions and rules ("grappled condition"), and items.
- `run_eval.py` prints hit@1, hit@5 and MRR for `fts`, `vector` and `hybrid`. **Acceptance for MVP: hybrid hit@5 ≥ 0.85 and ≥ the better of the two single modes.**
- Later this dataset moves into Langfuse Datasets, and LLM-as-judge scores answer faithfulness.

---

## 9. Observability with Langfuse (built in M6)

- Config lives in `Settings` (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` or the older
  `LANGFUSE_HOST`, `LANGFUSE_SAMPLE_RATE`), so keys in `.env` work for `uv run dnd ...`, not only exported
  variables. No keys → every call is a no-op. The client is built with `environment=ENV`.
- **One trace per web question; trace id = `query_log.id`** (a uuid4's hex is a valid Langfuse trace id), also
  written to `query_log.trace_id`. `observability.AskTrace` opens the root span `dnd-ask` (question, filters →
  answer and outcome metadata) and gives LangChain a `CallbackHandler(trace_context={trace_id, parent_span_id})`,
  so `dnd-retrieve` and `dnd-generate` hang under it.
- Everything is passed explicitly, not through the OpenTelemetry context: the streamed answer runs step by step
  in Starlette's thread pool, where a context opened in one step is gone in the next.
- The session id goes on the root span (`propagate_attributes`) and on LangChain runs (`langfuse_session_id`
  metadata); the prompt version is the trace version.
- Cached and limited answers produce a trace without a generation; failures set level `ERROR` with a short
  status message. 👍/👎 → `create_score("user_feedback", ±1, trace_id=...)`.
- Cost: the generation carries the model name (`gemini-2.5-flash`) and token usage; Langfuse prices it from its
  model table. The intent classifiers are plain spans, not generations (a decision model generates no text; its
  input tokens go into the span metadata): `IntentRunner.start(question, trace)` opens each `intent-<name>`
  span when the classifier starts, and the active one's `intent:<label>` tag is set on that span when the label
  arrives (the SDK only sets tags at span creation, so this writes the `langfuse.trace.tags` attribute).
- Audited 2026-12-13 with the Langfuse agent skill against langfuse.com/docs/observability/best-practices on a
  live trace: hierarchy, types (retriever, generation), names, root I/O, session, environment, version, tags and
  cost all present. Known leftovers: the classifier's structured-output chain adds ~9 LangChain-internal chain
  observations, the query embedding is not traced as an `embedding` observation, and Gemini thinking is not
  captured.
- Flushed on API shutdown (FastAPI lifespan) and after `dnd ask`.
- Tested against a local HTTP stand-in for the Langfuse API that decodes the OTLP spans (`tests/test_tracing.py`):
  trace tree, ids, session, outcome metadata, cached path, error path, feedback score. No account or network
  needed. A manual run with real Gemini showed usage on the generation (e.g. 2,339 in / 106 out tokens).
- Later: Prompt Management, eval datasets in Langfuse, LLM-as-judge scores on logged questions.
- Hosting: Langfuse Cloud to start, or self-host with the official Helm chart. It needs Postgres, ClickHouse,
  Redis and S3/MinIO, so it is heavier than this app.

---

## 10. Containerization

**Dockerfile** ([`Dockerfile`](Dockerfile), built in M5): three stages.

1. `web` (`node:22-trixie-slim`): `npm ci && npm run build`, which writes the UI bundle to `src/dnd_search/web/dist`.
2. `build` (`ghcr.io/astral-sh/uv:python3.15-trixie-slim` + `build-essential`, because `zstandard` has no
   Python 3.15 arm64 wheel): `uv sync --frozen --no-default-groups` (no dev or notebook groups; CPU-only torch on
   Linux), then the embedding model is downloaded into `HF_HOME=/app/models` *before* `COPY src`, so code changes
   don't re-download it. The project is installed editable, so `config.PROJECT_ROOT` is `/app`.
3. runtime (`python:3.15-slim-trixie`): Debian security upgrades, **system pip removed** (its vendored
   msgpack/urllib3/pkg_resources were the scanner's only Python findings), user `10001`, the venv, model, UI
   bundle and `data/snapshot/` copied in. `HF_HUB_OFFLINE=1`, `LOCAL_EMBED_DEVICE=cpu`. `ENTRYPOINT ["dnd"]`,
   default `CMD serve --host 0.0.0.0 --port 8000`; the same image runs `db upgrade`, `ingest run` and
   `ingest import`.

Size is ~2 GB: CPU torch (~700 MB), the model (418 MB), transformers/scipy/sklearn. Swapping torch for ONNX
Runtime could halve it later; not worth it yet.

**Memory:** indexing on CPU with the default batch of 32 was OOM-killed in a 2 GB Docker VM. The compose
`seed`/`ingest` jobs use `LOCAL_EMBED_BATCH_SIZE=8`. The K8s CronJob (M7) needs a memory limit of ≥ 2 Gi or the
same small batch.

**compose.yaml** runs `db` (`pgvector/pgvector:pg17`, a volume, a healthcheck), `migrate` (`dnd db upgrade`,
one-shot), `api` (waits for `migrate` to succeed; host port `API_PORT`, default 8000, bound to 127.0.0.1), and two
profile jobs: `seed` (import the bundled snapshot, then index) and `ingest` (crawl + index). Later it also runs
`langfuse` from their compose file.

**CI** (`ci.yml`, job `image`): Buildx build with the GitHub Actions cache, a smoke test (CLI, offline model load
with `--network none`, `/healthz`, the UI page), then Trivy (pinned to a commit SHA) failing on fixable HIGH or
CRITICAL findings. Dependabot also watches the Dockerfile's base images.

---

## 11. Kubernetes

Kustomize `base/` with `overlays/dev` and `overlays/prod`:

| Object | Notes |
|---|---|
| `Secret` dnd-secrets | `GOOGLE_API_KEY`, `DATABASE_URL`, `APP_PASSWORD_HASH`, `SESSION_SECRET`, `LANGFUSE_*`. Prod: External Secrets or Sealed Secrets, never committed |
| `ConfigMap` dnd-config | model names, `RETRIEVAL_K`, filter defaults, crawl rate |
| `Job` dnd-migrate | `alembic upgrade head`. An Argo CD/Helm hook, or run before rolling out the API |
| `Deployment` dnd-api | 2 replicas, readiness `/readyz`, liveness `/healthz`, requests 250m/512Mi, limits 1/1Gi, non-root, read-only root filesystem |
| `Service` + `Ingress` | TLS via cert-manager. Public URL; the app asks for the shared password (§7.2). Pass the real client IP (`X-Forwarded-For`) and allow long-lived SSE responses (read timeout ≥ 120 s, no response buffering) |
| `CronJob` dnd-ingest | weekly, `concurrencyPolicy: Forbid`, `activeDeadlineSeconds: 7200` |
| Postgres | **CloudNativePG** `Cluster` (1 instance plus scheduled backups to S3), the `pgvector` extension enabled via `postInitSQL`. Or a managed Postgres with pgvector |
| `HorizontalPodAutoscaler` | optional, CPU-based, 2–5 replicas |

CI/CD runs in GitHub Actions; see §11.2.

### 11.1 Target: Azure (AKS)

The app code is the same on Azure. Only the infrastructure, the `overlays/azure` Kustomize overlay and CI change.

**Azure resources** (one resource group, e.g. `rg-dnd-search`, defined as code in `infra/azure/main.bicep`; Terraform also works):

| Resource | SKU / setting (start small) | Replaces in the generic plan |
|---|---|---|
| **AKS** | Free tier control plane; 1 system node pool, 2× `Standard_B2s`/`B2ms` (or `D2s_v5`); OIDC issuer + Workload Identity enabled; Azure CNI Overlay; Container Insights optional | the "dev cluster" |
| **Azure Database for PostgreSQL – Flexible Server** | PG 17, Burstable `B1ms`/`B2s`, 32 GB; `azure.extensions = VECTOR,PG_TRGM`; private access in the AKS VNet (or public + firewall for dev); built-in backups (7–35 days) | CloudNativePG |
| **Azure Container Registry** | Basic; attached to AKS (`az aks update --attach-acr`) so pulls need no secret | GHCR |
| **Azure Key Vault** | Holds `GOOGLE_API_KEY`, `DATABASE_URL`, `APP_PASSWORD_HASH`, `SESSION_SECRET`, `LANGFUSE_*` | Sealed/External Secrets |
| **User-assigned managed identity** + federated credential | Bound to the `dnd` service account via Workload Identity; has Key Vault "Secrets User" and Blob "Data Contributor" | stored credentials |
| **Storage account (Blob)** | Container `snapshots/` for `pages.jsonl.gz` exports | git / S3 |
| **Application Gateway for Containers** (Gateway API) | Plus cert-manager with Let's Encrypt, or a managed certificate | ingress controller |
| **Log Analytics workspace** | Optional, for Container Insights logs and metrics | — |

**Kustomize `deploy/k8s/overlays/azure/`:**
- `ServiceAccount dnd` with the `azure.workload.identity/client-id` annotation; pods labelled `azure.workload.identity/use: "true"`.
- `SecretProviderClass` (Secrets Store CSI driver, the AKS add-on `azure-keyvault-secrets-provider`) syncs the Key Vault secrets into the `dnd-secrets` Kubernetes Secret. The base manifests stay unchanged.
- `Gateway` + `HTTPRoute` in place of `Ingress`. Public URL; the app itself asks for the shared password (§7.2). Check that the gateway forwards `X-Forwarded-For` and does not buffer or time out SSE streams. Optional: Azure Front Door with WAF and rate rules in front if traffic or abuse grows.
- No Postgres manifest. `DATABASE_URL` points to the Flexible Server with `sslmode=require`.
- Image: `<acr>.azurecr.io/dnd-quick-search:<sha>`.
- The `ingest` CronJob gains a final step, `dnd ingest export --to az://snapshots/pages.jsonl.gz`, using `azure-storage-blob` with `DefaultAzureCredential` (Workload Identity, no keys).

**Database setup:**
1. Allow the extensions in the server parameter `azure.extensions` (`VECTOR`, `PG_TRGM`). Otherwise `CREATE EXTENSION vector` fails.
2. The `dnd-migrate` Job runs `alembic upgrade head` as before.
3. **Check the pgvector version** (`SELECT extversion FROM pg_extension WHERE extname='vector'`). §6 uses `hnsw.iterative_scan`, which needs ≥ 0.8. If it's older, raise `candidates` for filtered vector search instead (e.g. 200), then filter.
4. Later: passwordless Entra ID login for the app identity instead of a password in Key Vault.

**CI/CD:** fully automated in GitHub Actions with OIDC sign-in to Azure (§11.2).

**LLM provider on Azure:**
- **Decided: keep Gemini** (outbound HTTPS from AKS; allow egress if you lock it down). `GOOGLE_API_KEY` lives in Key Vault.
- Possible later: **Azure OpenAI**, keeping traffic and billing inside Azure. Change `init_chat_model("azure_openai:<deployment>")` plus `AzureOpenAIEmbeddings` (`langchain-openai`). The embedding dimension changes, so run a full re-index (the `embed_model` column handles that). Both stay config-only switches.

**Langfuse on Azure:** Langfuse Cloud (simplest), or self-host on AKS with the Helm chart: Azure Blob as its object store, and its own Postgres database (it can share the Flexible Server). ClickHouse and Redis run in the cluster or as managed services.

**Rough sizing:** 2 small nodes + Burstable Postgres + ACR Basic + Key Vault + Blob is enough for a personal or small-team app. The nodes and the database are the main costs. Check the Azure pricing calculator for your region; stopping the AKS cluster and the Postgres server when idle cuts cost during development.

**Azure deployment steps (part of M7):**
1. `az deployment group create` → AKS, Postgres, ACR, Key Vault, identity, Blob.
2. Put the secrets into Key Vault.
3. Install cert-manager; enable the Key Vault CSI and Application Gateway for Containers add-ons.
4. Set up GitHub OIDC and the `prod` environment (§11.2), then merge to `main`: the deploy workflow pushes the image, runs migrations and rolls out. Seed from the snapshot (`dnd ingest import`) or start the first crawl Job once.
5. Smoke test (the deploy workflow repeats it on every release): `/readyz` is green, `/ask "What does Fireball do?"` returns a cited answer, and the CronJob runs once manually (`kubectl create job --from=cronjob/dnd-ingest ingest-now`).

### 11.2 CI/CD with GitHub Actions

Everything from a pull request to a running app on AKS is automated. The only manual step is **approving production deploys** in GitHub.

```
PR opened ──► ci.yml: lint · types · tests (Postgres service) · docker build + scan · manifest check
          └─► security.yml: CodeQL · secret scan · dependency review
          └─► infra.yml (if infra/** changed): Bicep lint + what-if, posted as a PR comment
merge to main ──► deploy.yml: build + push image to ACR ──► ⏸ approval (env "prod")
                   ──► migrate Job ──► rollout ──► smoke test ──► ✅  (❌ → automatic rollback)
nightly ──► eval.yml (retrieval + intent eval against prod) ──► issue if below threshold
weekly  ──► snapshot.yml: latest pages.jsonl.gz from Blob ──► PR into data/snapshot/
```

**Workflows (`.github/workflows/`):**

| Workflow | Trigger | Jobs |
|---|---|---|
| `ci.yml` | every PR and push to `main` | **lint:** `uv sync --frozen`, `uv lock --check`, `ruff check`, `ruff format --check`, `mypy src`. **test:** `pytest` with a `pgvector/pgvector:pg17` service container. Embeddings and the LLM are faked (`DeterministicFakeEmbedding`, `FakeListChatModel` from `langchain_core`), so CI needs **no Gemini key and costs nothing**. Covers parser fixtures, chunker, RRF SQL, API routes and the **login flow** (redirect, 401, wrong password, cookie expiry, logout). **image:** `docker build` (cached with `type=gha`), `hadolint`, **Trivy** scan (fail on CRITICAL). **manifests:** `kustomize build overlays/azure \| kubeconform -strict` |
| `security.yml` | PRs, push to `main`, weekly | CodeQL (Python + JavaScript), **gitleaks** secret scan, `actions/dependency-review-action` on PRs |
| `deploy.yml` | push to `main` (after `ci.yml` passes), manual dispatch | **build-push:** `azure/login` (OIDC) → push to ACR as `sha-<short>` with SBOM + provenance. **deploy** (GitHub Environment `prod`, required reviewer = you): `azure/aks-set-context` → `kustomize edit set image` → run the `dnd-migrate` Job and `kubectl wait --for=condition=complete` → `kubectl apply -k overlays/azure` → `kubectl rollout status`. **smoke:** log in with `SMOKE_TEST_PASSWORD`, check `/readyz`, `POST /search "fireball"` returns `spell:fireball` in the top 3 (no LLM cost). On failure: `kubectl rollout undo` and the job fails. `concurrency: deploy-prod` so deploys never overlap |
| `infra.yml` | PRs touching `infra/**`; push to `main` | PR: `az bicep build` + `az deployment group what-if`, result posted as a PR comment. Main: `az deployment group create`, gated by the `prod` environment approval |
| `eval.yml` | nightly, manual, or PR label `run-eval` | Runs `eval/run_eval.py` (and the §14 intent eval once it exists) against the deployed app's `/search` with the smoke-test login. If hybrid hit@5 < 0.85, it opens a GitHub issue |
| `snapshot.yml` | weekly (after the ingest CronJob), manual | Downloads the latest `pages.jsonl.gz` from Blob (OIDC) and opens a PR updating `data/snapshot/` if it changed, so **the repo always has a recent offline copy of the wiki** |

The scraping itself stays in the K8s `CronJob`, not in GitHub Actions: the database is private inside the Azure VNet, and runners would need network access to it.

**Dependabot (`.github/dependabot.yml`):** weekly updates for `uv` (Python), the Docker base image and GitHub Actions. CI runs on each update PR. Actions are pinned to commit SHAs.

**Secrets and settings in GitHub (no long-lived Azure keys):**
- **Federated credential (OIDC):** an Entra app / managed identity trusts `repo:<owner>/dnd-quick-search:environment:prod` and `:ref:refs/heads/main`. Roles: `AcrPush` on the registry, `Azure Kubernetes Service Cluster User` + namespace-scoped RBAC on AKS, `Contributor` on the resource group only for `infra.yml`.
- **Repository/environment variables:** `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `ACR_NAME`, `AKS_RESOURCE_GROUP`, `AKS_CLUSTER`, `APP_URL`.
- **Environment secret:** `SMOKE_TEST_PASSWORD` (the shared password, used only by smoke and eval jobs).
- **Not in GitHub:** `GOOGLE_API_KEY`, `APP_PASSWORD_HASH`, `SESSION_SECRET`, `DATABASE_URL`. These live only in Key Vault and reach pods through the CSI driver.

**Repository settings:**
- Branch protection on `main`: required checks `lint`, `test`, `image`, `manifests` and CodeQL; linear history; no force pushes.
- Environment `prod`: required reviewer, and deployments allowed only from `main`.
- The default branch is `main` (renamed from `master`). Workflows trigger on `main`.

**Rollback:** re-run `deploy.yml` on an older commit (manual dispatch with a `sha` input), or `kubectl rollout undo`. Migrations must stay backward compatible for one release (add columns first, remove them in a later release) so a rollback never breaks the database.

**Later:** move deploys to GitOps (the AKS Flux extension watching `overlays/azure`, with CI only committing the new image tag); a staging namespace that deploys automatically before prod; Playwright browser tests of the UI.

---

## 12. Milestones

| # | Milestone | Deliverable / done when |
|---|---|---|
| **M0** | Skeleton | src layout, config, CLI stub, ruff/pytest, `compose.yaml` with pgvector, alembic migration #1. `docker compose up db && uv run alembic upgrade head` works. **`ci.yml` (lint + test) and `security.yml` run on every PR**; branch protection on `main` |
| **M1** | Scraper + raw store | `dnd ingest crawl` mirrors all ~2.7k pages into `raw_pages`. Parser fixture tests pass. A second run fetches only changed pages. `export`/`import` snapshot works offline |
| **M2** | Chunk + embed | `dnd ingest index` fills `chunks` with embeddings. Re-running with no changes embeds 0 chunks |
| **M3** | Hybrid retrieval | `dnd search` works in all 3 modes. Golden set written. Hybrid hit@5 ≥ 0.85 |
| **M4** | RAG + API | `dnd ask` and `POST /ask` return cited answers. `/search`, `/healthz`, `/readyz` work. Integration test runs against a seeded DB |
| **M4b** | Simple web UI + password + guards | Opening the app shows the password page; a wrong password is refused and rate-limited; after login the `GET /` page works on desktop and mobile; answers stream with clickable citations; 👍/👎 saved. Rate limits, input limits, daily budget cap and answer cache active (§7.1, §7.2). CSP header set |
| **M5** ✅ | Docker | The image builds and the full stack runs via compose: migrate → import snapshot → log in → ask. CI builds and Trivy-scans the image on every PR |
| **M6** ✅ | Langfuse | Traces show up in Langfuse with retrieval and generation spans. The app works the same with keys unset |
| **M7** | Kubernetes (Azure AKS) | Bicep provisions the Azure resources (§11.1). The `azure` overlay deploys to AKS. The CronJob runs once successfully and exports the snapshot to Blob. Gateway is public over HTTPS, the password page protects the app, and SSE streaming works through it. **`deploy.yml` deploys automatically on merge to `main` after your approval**, with migrations, smoke test and rollback; `infra.yml`, `eval.yml` and `snapshot.yml` run (§11.2) |
| **M8** ✅ | System 1 intent logging | Classifiers A (rules) + B (Cloudflare Clef decision model) run in parallel with retrieval. An additive Alembic migration adds `query_classifications` (+ `query_labels`) (§4.1), and every query's classes are saved there and as Langfuse tags. `dnd stats intents` shows the category mix. Intent eval set exists (§14) |
| **M9** | Trained classifier + routing | Classifier C trained on synthetic + logged queries, compared in shadow mode. Optional soft category boost in retrieval and an `out_of_scope` short-circuit, kept only if the retrieval eval does not drop |
| later | Quality | reranker, the 2024 rules wiki as a second `source`, a UI, fine-tuned encoder (classifier D) |

The **"quick RAG"** you asked for first is **M0–M4**, with the simple UI in **M4b**; M5–M7 follow on the same code without rewrites.

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| The wiki changes its HTML or blocks scraping | Fixture tests catch parser drift. Never overwrite good rows with failures. The JSONL snapshot is the backup. Polite rate limit and UA |
| Parsing loses table or tab content | Tab→section handling. Fixture tests for class tables and tabbed lineages |
| Homebrew/UA answers presented as official rules | Metadata flags, excluded by default. Show the source book in citations |
| Embedding API limits or costs | Embed incrementally by content hash. The whole corpus is only a few M tokens; re-embedding is rare |
| Python 3.15 wheels missing | Pin 3.14 if the build fails |
| Shared password leaks or is guessed | Argon2 hash only, login rate limit and failure delay, alerts on failed logins; rotate by changing the hash and bumping `PASSWORD_VERSION` (logs everyone out) (§7.2) |
| LLM costs and abuse | Password first, then per-IP rate limits, input limits, daily budget cap with search-only fallback, answer cache, Gemini quota alerts (§7.2) |
| A bad release reaches prod | CI tests + image scan on every PR, manual approval, smoke test after rollout, automatic `rollout undo`, backward-compatible migrations (§11.2) |
| Leaked CI credentials | OIDC federated credentials only (no stored Azure secrets), least-privilege roles, runtime secrets only in Key Vault, gitleaks scan (§11.2) |
| XSS through LLM output in the UI | `react-markdown` (no raw HTML), only http(s) and citation links, strict CSP, all assets self-hosted (§7.1) |
| Azure Postgres pgvector older than 0.8 or extension not allowed | Allow `VECTOR` in `azure.extensions`; check `extversion`; fall back to a larger candidate pool (§11.1) |
| Azure costs while idle | Smallest Burstable/B-series SKUs; stop AKS and Postgres when not in use during development |
| License (CC BY-SA 3.0) | Always cite the URL. Attribute and share alike if the data or repo is public |

---

## 14. Future: a "System 1" query classifier

> **Status (M8, built 2026-12-13):** classifiers A (`intent/rules.py`) and B (`intent/system_one.py`) run in the
> background for every web question (`intent/registry.py`); labels go to `query_classifications` (migration
> 0004) and to the Langfuse trace (`intent-<name>` spans, `intent:<label>` tag on the active one).
> Differences from the plan below:
> - B is a **decision model**, not an LLM (changed 2026-12-13, after a first version on `gemini-3.5-flash-lite`
>   reached 0.99 on the eval set): Cloudflare Workers AI `@cf/cloudflare/clef-2`, one `choice` question over
>   the 12 labels, each with a short description (`system_one.CRITERIA`). It returns a probability per label in
>   one pass, with no generated text to parse. Why Clef: it is a "System One" decision model, it fits the
>   Workers free allocation (10,000 neurons/day), and allows 500 requests/min. TypeSafe AI's Jev speaks the
>   same `/systemone` format and is wired in as `jev`, but has no free tier, so it is off by default.
> - `state` carries the question plus the page titles A's title index finds in it, with their categories
>   ("extract, then decide"). Without them clef-flash scored 0.84 (named subclasses and feats went to their
>   class); with them 0.95. Entities come from the same index; `secondary` is every other label with
>   probability ≥ 0.2.
> - Model choice: clef-2 0.99 (p50 181 ms, ~740 input tokens ≈ 16 neurons → ~600 questions/day free) vs.
>   clef-flash 0.95 (p50 119 ms, ≈ 2.5 neurons → ~3,900/day). clef-2 is the default; `INTENT_CLEF_MODEL`
>   switches.
> - Free-tier stopper (migration 0005, `intent/budget.py`): `inference_usage` counts calls, tokens and estimated
>   neurons per UTC day; past `INTENT_CLEF_DAILY_NEURONS` (9,000 of the free 10,000) the call is skipped
>   (`unknown`, a warning in the trace) until 00:00 UTC, and Cloudflare's own "allocation used up" (429, code
>   3036) marks the day as used up. `dnd intent usage` shows it; docs/cloudflare-workers-ai.md is the setup and
>   limits guide. Each Clef call is a Langfuse generation (`clef-decision`) under `intent-clef`: request,
>   probabilities, tokens, list-price cost, neurons.
> - Phase 1 does not wait at all (no 300 ms budget): results are saved whenever they finish, after the
>   query_log row exists. The budget only matters for routing (phase 2).
> - Intent eval on 147 hand-labeled questions: rules 0.93 accuracy / 0.92 macro-F1 (<1 ms), clef-2 0.99 /
>   0.99. Both optimistic: A's keywords and B's option descriptions were written while looking at the set's
>   misses. B is active, A runs in shadow mode; if B cannot start, A becomes the active one.
> - Not built yet: classifiers C and D, `dnd intent gen-synthetic` / `train`, a backfill command, the
>   daily roll-up table. Those belong to M9.

**Goal:** before (or next to) retrieval, a fast, cheap "System 1" model decides what kind of question it is. "System 1" means the fast, intuitive kind of thinking, as opposed to the slow, deliberate "System 2" of the main RAG LLM. **First job: logging.** It should show which types of questions people ask most. **Second job, optional and later:** help retrieval and routing.

### 14.1 Labels

One `QueryIntent` result per query, matching `raw_pages.category`, so predictions can be compared with what retrieval actually found:

```python
class QueryIntent(BaseModel):
    primary: Literal["spell", "class", "subclass", "lineage", "feat", "background",
                     "item", "rules", "character_creation", "lore", "other", "out_of_scope"]
    secondary: list[str] = []       # e.g. "Can a Wizard cast Fireball?" → primary=spell, secondary=[class]
    entities: list[str] = []        # named things: "Fireball", "Wizard", "Sentinel"
    confidence: float               # 0–1
```

`rules` covers combat, conditions, actions, resting and so on. `out_of_scope` covers non-D&D questions and prompt-injection attempts.

### 14.2 Classifier candidates (try them side by side)

| # | Classifier | How | Expected latency / cost | Labels needed |
|---|---|---|---|---|
| A | **Rules + title lookup** (baseline) | Match the query against known page titles (`raw_pages.title`, trigram/aho-corasick) → category of the matched page; keyword lists ("cast", "spell slot" → spell) | <5 ms, free | none |
| B | **Hosted decision model** ("System One", not an LLM) | Cloudflare Workers AI `clef-flash`: one `choice` question whose options are the labels with short descriptions → a probability per label (Jev, same API, as a paid alternative) | ~120–350 ms, free tier (10k neurons/day) | none (zero-shot) |
| C | **Embedding classifier** | Reuse the **query embedding we already compute for vector search** → logistic regression or kNN (scikit-learn) | ~1 ms extra, free | ~1–2k labeled queries |
| D | **Fine-tuned small encoder** (later) | ModernBERT/DistilBERT via `transformers`, multi-label head, run on CPU in the API pod | ~10–30 ms on CPU, free | ~2k+ labeled queries |

**Free training data:** the corpus already has labels. For a sample of pages, the LLM writes 3–5 realistic user questions per page (e.g. "what's the range of fireball", "how does a level 5 evocation wizard work"). The label is the page's category. This gives a few thousand synthetic examples for C and D. Real logged queries, hand-checked, are added over time.

**Plan:** start with **A + B together** (no training data needed), log both, then train **C** on the synthetic data plus logged queries and compare. Keep whichever wins on accuracy per millisecond. B also stays useful as a "teacher" that labels new logged queries.

### 14.3 Where it sits in the chain

```
question ─┬─► System 1 classifier ──► intent ──► query_log + Langfuse tags
          └─► HybridRetriever ──► LLM ──► answer
```

- **Logging only (phase 1):** the classifier runs **in parallel** with retrieval (`RunnableParallel`), so it adds no latency. If it fails or times out (300 ms budget), it logs `unknown` and the answer is unaffected.
- **Routing (phase 2, behind a flag):** the intent becomes a **soft boost** in retrieval (e.g. +0.01 RRF bonus for chunks in the predicted category), applied only when `confidence ≥ 0.8`. It is never a hard filter, because a wrong label would then hide the right answer. `out_of_scope` gets a short polite reply with no retrieval and no LLM call. This phase needs a fast classifier (A or C), since it is no longer parallel.
- **Shadow mode:** `INTENT_CLASSIFIERS=rules,clef,embed_lr` runs several at once; one is marked `active`, the rest are only logged. New models get tried on real traffic with no risk.

### 14.4 Logging and analytics

Every query is already in `query_log` (§4, from M4b). Each classifier's decision goes into **`query_classifications`** (§4.1), one row per query per classifier and version, with the active one flagged. Human or teacher-model labels go into `query_labels`.

Example analytics queries (`dnd stats intents` wraps them):

```sql
-- Most-asked categories in the last 30 days (active classifier)
SELECT primary_category, count(*) FROM query_classifications
WHERE is_active AND created_at > now() - interval '30 days'
GROUP BY 1 ORDER BY 2 DESC;

-- Agreement between the prediction and what retrieval found
SELECT c.classifier, avg((c.primary_category = ANY(q.retrieved_categories))::int) AS agreement
FROM query_classifications c JOIN query_log q ON q.id = c.query_id GROUP BY 1;
```

- The same intent goes into the **Langfuse trace** as `tags=["intent:spell"]` and `metadata={"intent": ...}`, so Langfuse dashboards can filter and count by category.
- **Built-in quality signal:** compare `primary_category` with `query_log.retrieved_categories`. Agreement rate per classifier is a free accuracy proxy with no hand labels.
- `dnd stats intents --since 7d` prints the category mix, top entities (most-asked spells and classes), classifier agreement and the share of 👎 per category. Weak categories show where to improve parsing or chunking.
- Optional later: a `/stats` page or a Grafana panel on `query_log` + `query_classifications`.

### 14.5 Evaluation

- `eval/intent_golden.jsonl`: ~150 hand-labeled queries covering all categories, including tricky ones ("Can a Hexblade use Eldritch Smite with a pact weapon?" → subclass + rules), plus out-of-scope and injection examples.
- `eval/run_intent_eval.py` reports per-classifier accuracy, macro-F1, a confusion matrix, p50/p95 latency and cost per 1k queries.
- When routing is on (phase 2), rerun the retrieval eval (§8) with routing on and off. The boost stays only if hybrid hit@5 does not drop.

### 14.6 Code layout additions

```
src/dnd_search/intent/
├── schema.py        # QueryIntent, category enum shared with the parser
├── rules.py         # classifier A
├── system_one.py    # classifier B (Cloudflare Clef / Jev decision model)
├── budget.py        # daily Workers AI neuron budget (the free-tier stopper)
├── embed_clf.py     # classifier C (sklearn, model file loaded at startup)
├── registry.py      # active + shadow classifiers from config, timeouts, parallel run
└── train.py         # synthetic question generation + training for C
```

New CLI: `dnd intent classify "..."`, `dnd intent gen-synthetic`, `dnd intent train`, `dnd stats intents`.

---

## 15. Decisions so far

- **Deploy target:** Azure AKS (§11.1).
- **LLM:** Gemini for answers (§2, §11.1).
- **Embeddings:** local `BAAI/bge-base-en-v1.5` via sentence-transformers (§2, decision 4).
- **Access:** public URL protected by one shared password, with a signed session cookie (§7.2).
- **CI/CD:** GitHub Actions with OIDC to Azure; automatic deploy on merge to `main` after a manual approval (§11.2).
- **UI:** a super simple single page served by FastAPI (§7.1).
- **Future:** a System 1 query classifier, first for logging (§14).

## 16. Open questions

1. **Include UA/homebrew** content in the index (flagged and filtered), or skip it at crawl time?
2. **Snapshot in git:** `snapshot.yml` opens a weekly PR updating `data/snapshot/pages.jsonl.gz` (§11.2). Keep that, or store the snapshot only in Blob?
3. **2024 rules** (`dnd2024.wikidot.com`): in scope later? The schema already allows a second source.
4. **Query classifier labels:** is the category list in §14.1 right, or do you want finer types (e.g. `condition`, `combat`, `multiclass`)? (Query text is stored without IPs for 90 days, per §7.2; change if you prefer.)
5. **Azure details:** which region and subscription? Custom domain name for the public app?
6. **Usage limits:** are the starting rate limits (10/min, 100/day per IP) and a daily LLM budget right for you? What daily budget, in dollars?
7. **Login and environments:** is a 7-day session right? Prod only, or also a staging environment that deploys automatically before prod?
