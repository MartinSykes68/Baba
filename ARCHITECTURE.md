# News Scenario Analysis System — Requirements & Architecture

## 1. Vision & Objectives

Build an intelligent, multi-agent system that continuously monitors international, UK political, and business news to:

1. **Collect** news articles from multiple sources daily
2. **Cluster** related reports and identify entity relationships
3. **Generate scenarios** for what might happen next based on emerging patterns
4. **Assess impact** on supply chains and business activities
5. **Identify companies** (UK FTSE / US S&P 500) that will benefit or lose from each scenario
6. **Maintain temporal awareness** — daily incremental updates with 30-day rolling window

---

## 2. System Requirements

### 2.1 Functional Requirements

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-01 | Collect news from ≥3 sources covering international, UK politics, and business | Must |
| FR-02 | Extract entities (companies, people, countries, events) from articles | Must |
| FR-03 | Cluster articles by topic/event using semantic similarity | Must |
| FR-04 | Track cluster evolution over time (emerging, growing, declining) | Must |
| FR-05 | Identify relationships between clusters (causal, correlated, opposing) | Must |
| FR-06 | Generate forward-looking scenarios from cluster analysis | Must |
| FR-07 | Assess supply chain and business impact per scenario | Must |
| FR-08 | Map impacts to specific UK/US listed companies | Must |
| FR-09 | Expire articles older than 30 days from active analysis | Must |
| FR-10 | Run daily collection and analysis cycles | Must |
| FR-11 | Produce daily summary reports with scenarios and company impacts | Should |
| FR-12 | Provide confidence scores for scenarios | Should |
| FR-13 | Track scenario accuracy over time (retrospective validation) | Could |

### 2.2 Non-Functional Requirements

| ID | Requirement |
|----|-------------|
| NFR-01 | Process a daily intake of ~500-2,000 articles within 30 minutes |
| NFR-02 | Run on a single machine (no distributed infrastructure required) |
| NFR-03 | Persist all data locally (SQLite + ChromaDB) |
| NFR-04 | Modular agent design — each agent independently testable |
| NFR-05 | Configurable LLM backend (Claude, OpenAI, or local models) |
| NFR-06 | Graceful degradation if a news source is unavailable |

---

## 3. Architecture Overview

### 3.1 Multi-Agent Design

The system uses a **pipeline-with-feedback architecture** orchestrated by a central coordinator. Each agent is a specialized Python module with a clear interface, sharing state through a common data store.

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ORCHESTRATOR                                 │
│              (Daily scheduler + Pipeline coordinator)               │
│                                                                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐           │
│  │Collection│→ │Clustering│→ │ Scenario │→ │  Impact  │           │
│  │  Agent   │  │  Agent   │  │  Agent   │  │  Agent   │           │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘           │
│       ↕              ↕              ↕              ↕               │
│  ┌─────────────────────────────────────────────────────────┐       │
│  │              SHARED DATA STORE                          │       │
│  │  ┌─────────┐  ┌──────────┐  ┌───────────┐              │       │
│  │  │ SQLite  │  │ ChromaDB │  │  JSON/FS  │              │       │
│  │  │Articles │  │Embeddings│  │  Reports  │              │       │
│  │  │Entities │  │ Vectors  │  │ Scenarios │              │       │
│  │  │Clusters │  │          │  │           │              │       │
│  │  └─────────┘  └──────────┘  └───────────┘              │       │
│  └─────────────────────────────────────────────────────────┘       │
│                                                                     │
│  ┌──────────┐                                                      │
│  │  Time    │  (30-day rolling window, decay scoring,              │
│  │ Manager  │   daily cleanup, temporal metadata)                  │
│  └──────────┘                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 3.2 Agent Responsibilities

#### Agent 1: Collection Agent (`agents/collector.py`)
- **Purpose**: Gather news articles from multiple sources
- **Sources**:
  - The Guardian API (free, excellent UK politics + international + business)
  - NewsAPI.org (broad international coverage, 50k+ sources)
  - GNews API (supplementary, 60k+ sources)
  - RSS feeds (BBC News, Reuters, Financial Times headlines)
- **Output**: Normalised article records with metadata
- **Schedule**: Runs every collection cycle (configurable, default daily)
- **Deduplication**: Fuzzy title matching + URL dedup to avoid processing the same story twice

#### Agent 2: Clustering Agent (`agents/clusterer.py`)
- **Purpose**: Group related articles into topic clusters, extract entities, build relationships
- **Pipeline**:
  1. **Embed** articles using sentence-transformers (`all-MiniLM-L6-v2` for speed, upgradeable to `BGE-M3` or `Qwen3-Embedding`)
  2. **Reduce** dimensions with UMAP (preserves local structure for clustering)
  3. **Cluster** with HDBSCAN (density-based, handles noise, no pre-set k)
  4. **Extract entities** using spaCy NER (companies, people, locations, organisations)
  5. **Label clusters** using LLM summarisation of representative articles
  6. **Track evolution** — compare today's clusters with previous days using cosine similarity of cluster centroids
- **Output**: Cluster definitions with member articles, entities, labels, and temporal trajectory (emerging/growing/stable/declining)

#### Agent 3: Scenario Agent (`agents/scenario_generator.py`)
- **Purpose**: Analyse cluster patterns and generate forward-looking scenarios
- **Method**:
  1. Select significant clusters (by size, growth rate, entity importance)
  2. Identify inter-cluster relationships (shared entities, temporal co-occurrence, causal language)
  3. Use LLM to generate 2-4 plausible scenarios per significant cluster group
  4. Each scenario includes: narrative, probability estimate (high/medium/low), time horizon, key assumptions
  5. Cross-reference with historical patterns in the 30-day window
- **Output**: Structured scenario objects with metadata and confidence scores

#### Agent 4: Impact Agent (`agents/impact_assessor.py`)
- **Purpose**: Map scenarios to supply chain and business impacts, then to specific companies
- **Method**:
  1. For each scenario, identify affected **sectors** (using GICS sector classification)
  2. Map sector impacts to **supply chain nodes** (raw materials, manufacturing, logistics, retail)
  3. Classify impact as: disruption, opportunity, cost pressure, demand shift, regulatory change
  4. Match to **specific companies** from UK (FTSE 350) and US (S&P 500) universes
  5. Score each company as: strong benefit, mild benefit, neutral, mild negative, strong negative
  6. Use LLM reasoning with company sector/industry data for nuanced assessment
- **Output**: Company impact assessments linked to scenarios with reasoning

#### Time Manager (`core/time_manager.py`)
- **Purpose**: Enforce temporal rules across the system
- **Rules**:
  - Articles older than 30 days are marked as expired and excluded from active clustering
  - Cluster relevance decays over time (exponential decay function)
  - Scenarios are timestamped and versioned — previous day's scenarios are retained for comparison
  - Daily cleanup job removes expired data from active stores (archived to cold storage)
- **Decay Function**: `relevance = base_score * exp(-λ * days_old)` where λ is configurable (default 0.05)

#### Orchestrator (`core/orchestrator.py`)
- **Purpose**: Coordinate the daily pipeline
- **Flow**:
  1. Time Manager: expire old data
  2. Collection Agent: fetch new articles
  3. Clustering Agent: process all active articles (new + existing within 30-day window)
  4. Scenario Agent: generate/update scenarios
  5. Impact Agent: assess company impacts
  6. Report Generator: produce daily summary
- **Features**: Retry logic, error isolation (one agent failure doesn't crash the pipeline), run logging

---

## 4. Data Model

### 4.1 Core Entities (SQLite)

```sql
-- Articles table
articles (
    id              TEXT PRIMARY KEY,       -- UUID
    title           TEXT NOT NULL,
    content         TEXT,
    summary         TEXT,                   -- LLM-generated or API-provided
    url             TEXT UNIQUE,
    source          TEXT,                   -- guardian, newsapi, gnews, rss
    source_name     TEXT,                   -- "The Guardian", "BBC News", etc.
    category        TEXT,                   -- international, uk_politics, business
    published_at    DATETIME NOT NULL,
    collected_at    DATETIME NOT NULL,
    expires_at      DATETIME NOT NULL,      -- published_at + 30 days
    is_active       BOOLEAN DEFAULT TRUE,
    embedding_id    TEXT,                   -- Reference to ChromaDB vector
    entities_json   TEXT                    -- JSON array of extracted entities
)

-- Clusters table
clusters (
    id              TEXT PRIMARY KEY,
    label           TEXT,                   -- LLM-generated cluster label
    summary         TEXT,                   -- LLM-generated cluster summary
    category        TEXT,                   -- international, uk_politics, business
    first_seen      DATETIME,
    last_updated    DATETIME,
    article_count   INTEGER,
    trajectory      TEXT,                   -- emerging, growing, stable, declining, expired
    centroid_id     TEXT,                   -- ChromaDB vector for cluster centroid
    key_entities    TEXT,                   -- JSON array of top entities
    run_date        DATE                    -- Which daily run produced this
)

-- Cluster-Article membership
cluster_articles (
    cluster_id      TEXT,
    article_id      TEXT,
    similarity      REAL,                   -- Similarity to cluster centroid
    PRIMARY KEY (cluster_id, article_id)
)

-- Scenarios table
scenarios (
    id              TEXT PRIMARY KEY,
    title           TEXT,
    narrative       TEXT,                   -- Full scenario description
    probability     TEXT,                   -- high, medium, low
    confidence      REAL,                   -- 0.0 to 1.0
    time_horizon    TEXT,                   -- days, weeks, months
    key_assumptions TEXT,                   -- JSON array
    source_clusters TEXT,                   -- JSON array of cluster IDs
    created_at      DATETIME,
    updated_at      DATETIME,
    run_date        DATE,
    status          TEXT                    -- active, superseded, expired
)

-- Company impacts
company_impacts (
    id              TEXT PRIMARY KEY,
    scenario_id     TEXT,
    company_name    TEXT,
    ticker          TEXT,
    market          TEXT,                   -- UK, US
    sector          TEXT,                   -- GICS sector
    industry        TEXT,                   -- GICS industry
    impact_direction TEXT,                  -- strong_positive, mild_positive, neutral, mild_negative, strong_negative
    impact_category TEXT,                   -- disruption, opportunity, cost_pressure, demand_shift, regulatory
    reasoning       TEXT,                   -- LLM explanation
    supply_chain_node TEXT,                 -- raw_materials, manufacturing, logistics, retail, services
    run_date        DATE
)

-- Entity tracking
entities (
    id              TEXT PRIMARY KEY,
    name            TEXT,
    entity_type     TEXT,                   -- PERSON, ORG, GPE, EVENT
    first_seen      DATETIME,
    last_seen       DATETIME,
    mention_count   INTEGER,
    related_clusters TEXT                   -- JSON array of cluster IDs
)

-- Daily run log
runs (
    id              TEXT PRIMARY KEY,
    run_date        DATE,
    started_at      DATETIME,
    completed_at    DATETIME,
    status          TEXT,                   -- running, completed, failed
    articles_collected  INTEGER,
    clusters_formed     INTEGER,
    scenarios_generated INTEGER,
    companies_assessed  INTEGER,
    errors_json     TEXT
)
```

### 4.2 Vector Store (ChromaDB)

```
Collection: "article_embeddings"
  - id: article UUID
  - embedding: 384-dim vector (all-MiniLM-L6-v2) or 1024-dim (BGE-M3)
  - metadata: {source, category, published_at, cluster_id}

Collection: "cluster_centroids"
  - id: cluster UUID
  - embedding: mean of member article embeddings
  - metadata: {label, trajectory, article_count, run_date}
```

---

## 5. Technology Stack

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| **Language** | Python 3.11+ | Rich NLP/ML ecosystem, agent framework support |
| **Agent Orchestration** | Custom (no framework) | Simpler than LangGraph for this pipeline; avoids framework lock-in; each agent is a Python class with `run()` method |
| **Embeddings** | sentence-transformers (`all-MiniLM-L6-v2`) | Fast, lightweight (80MB), good clustering performance; upgradeable path to BGE-M3 |
| **Clustering** | HDBSCAN + UMAP | Density-based (no pre-set k), handles noise, proven for news clustering |
| **NER** | spaCy (`en_core_web_trf`) | Accurate transformer-based NER for entities |
| **Vector Store** | ChromaDB | Lightweight, persistent, metadata filtering, perfect for <100k articles |
| **Relational Store** | SQLite | Zero-config, file-based, sufficient for single-machine operation |
| **LLM Integration** | Anthropic Claude API (primary) | Scenario generation, impact reasoning, cluster labelling |
| **News Sources** | Guardian API, NewsAPI, RSS | Broad coverage, free tiers available |
| **Topic Modelling** | BERTopic (optional) | Temporal topic tracking with `topics_over_time` for cluster evolution |
| **Scheduling** | APScheduler / cron | Daily pipeline execution |
| **Reporting** | Jinja2 templates | HTML/Markdown daily reports |

### Why Custom Orchestration Over LangGraph/CrewAI?

After evaluating the major frameworks:

- **LangGraph**: Powerful but introduces significant complexity for what is fundamentally a sequential pipeline with shared state. The graph abstraction adds overhead without proportional benefit here.
- **CrewAI**: Role-based metaphor is appealing but adds abstraction layers that make debugging harder. Logging issues in production are well-documented.
- **AutoGen**: Conversation-centric model doesn't align well with a data-processing pipeline.

**Our approach**: Each agent is a plain Python class implementing a `BaseAgent` interface. The orchestrator calls them in sequence, passing shared state through the data store. This gives us:
- Full debuggability (standard Python debugging)
- No framework version churn risk
- Easy testing (each agent testable in isolation)
- Clear data flow (SQLite + ChromaDB are the integration points)

The LLM is used as a **tool within agents** (for summarisation, scenario generation, impact reasoning) rather than as the orchestration layer itself.

---

## 6. Data Flow — Daily Cycle

```
06:00  ┌─────────────────────────────────────────────────┐
       │ TIME MANAGER                                     │
       │ • Mark articles > 30 days as expired             │
       │ • Recalculate relevance decay scores             │
       │ • Archive expired clusters and scenarios         │
       │ • Log cleanup statistics                         │
       └──────────────────────┬──────────────────────────┘
                              ▼
06:05  ┌─────────────────────────────────────────────────┐
       │ COLLECTION AGENT                                 │
       │ • Query Guardian API (politics, business, world) │
       │ • Query NewsAPI (top headlines + keyword search)  │
       │ • Parse RSS feeds (BBC, Reuters)                  │
       │ • Deduplicate against existing articles           │
       │ • Store new articles → SQLite                     │
       │ • Generate embeddings → ChromaDB                  │
       └──────────────────────┬──────────────────────────┘
                              ▼
06:15  ┌─────────────────────────────────────────────────┐
       │ CLUSTERING AGENT                                 │
       │ • Load all active article embeddings             │
       │ • UMAP dimensionality reduction                  │
       │ • HDBSCAN clustering                             │
       │ • Extract entities per cluster (spaCy)           │
       │ • Label clusters via LLM                         │
       │ • Compare with previous day's clusters           │
       │ • Calculate trajectories (emerging/growing/etc)  │
       │ • Store cluster data → SQLite + ChromaDB         │
       └──────────────────────┬──────────────────────────┘
                              ▼
06:25  ┌─────────────────────────────────────────────────┐
       │ SCENARIO AGENT                                   │
       │ • Select top clusters by significance score      │
       │ • Identify inter-cluster relationships           │
       │ • Build context from cluster summaries + entities│
       │ • LLM generates 2-4 scenarios per cluster group  │
       │ • Score probability and confidence               │
       │ • Compare with previous scenarios (continuity)   │
       │ • Store → SQLite                                 │
       └──────────────────────┬──────────────────────────┘
                              ▼
06:30  ┌─────────────────────────────────────────────────┐
       │ IMPACT AGENT                                     │
       │ • For each active scenario:                      │
       │   - Map to GICS sectors                          │
       │   - Identify supply chain nodes affected         │
       │   - Score impact on FTSE 350 / S&P 500 companies│
       │   - Generate reasoning via LLM                   │
       │ • Store company impacts → SQLite                 │
       └──────────────────────┬──────────────────────────┘
                              ▼
06:35  ┌─────────────────────────────────────────────────┐
       │ REPORT GENERATOR                                 │
       │ • Compile daily summary                          │
       │ • Top scenarios with confidence scores           │
       │ • Company watchlist (biggest movers)             │
       │ • Cluster evolution (what's new/growing)         │
       │ • Output: HTML + JSON                            │
       └─────────────────────────────────────────────────┘
```

---

## 7. Company Universe

### UK Market (FTSE 350)
- Source: London Stock Exchange published constituents
- Sectors: All GICS sectors represented
- Data: Company name, ticker, sector, industry, market cap tier
- Update: Monthly refresh of constituents

### US Market (S&P 500)
- Source: Wikipedia S&P 500 list (reliable, frequently updated) or `yfinance`
- Sectors: All GICS sectors represented
- Data: Company name, ticker, sector, industry, market cap tier
- Update: Monthly refresh of constituents

### GICS Sector Classification
The Global Industry Classification Standard provides the mapping layer between news events and company impacts:

```
Energy, Materials, Industrials, Consumer Discretionary,
Consumer Staples, Health Care, Financials, Information Technology,
Communication Services, Utilities, Real Estate
```

Each company is tagged with its GICS sector and industry, enabling the Impact Agent to reason about sector-level supply chain effects and then drill down to specific companies.

---

## 8. Time Management Design

### 8.1 Rolling Window
```
Day 1:  [Articles 1-500]
Day 2:  [Articles 1-500] + [Articles 501-1000]
...
Day 30: [Articles 1-500] ... [Articles 14501-15000]
Day 31: [Articles 501-15500]  ← Day 1 articles expired
```

### 8.2 Temporal Decay
Articles and clusters lose relevance over time:
```python
def relevance_score(base_score: float, days_old: int, decay_rate: float = 0.05) -> float:
    """Exponential decay: score diminishes as article ages."""
    return base_score * math.exp(-decay_rate * days_old)
```

A 7-day-old article retains ~70% relevance. A 20-day-old article retains ~37%. A 30-day-old article retains ~22% before expiry.

### 8.3 Cluster Lifecycle
```
EMERGING  →  GROWING  →  STABLE  →  DECLINING  →  EXPIRED
(new today)  (adding     (steady     (losing       (all articles
              articles)   state)      articles)     expired)
```

### 8.4 Scenario Versioning
- Each daily run produces a new set of scenarios
- Scenarios are linked to their predecessors via cluster lineage
- A scenario that persists across multiple days gains confidence
- Superseded scenarios are retained for audit trail

---

## 9. Project Structure

```
news-scenario-analysis/
├── README.md
├── ARCHITECTURE.md                  # This document
├── pyproject.toml                   # Project config + dependencies
├── config/
│   ├── settings.yaml                # Main configuration
│   └── companies/
│       ├── ftse350.json             # UK company universe
│       └── sp500.json               # US company universe
├── src/
│   └── news_scenarios/
│       ├── __init__.py
│       ├── main.py                  # Entry point
│       ├── core/
│       │   ├── __init__.py
│       │   ├── orchestrator.py      # Pipeline coordinator
│       │   ├── time_manager.py      # Temporal logic
│       │   ├── database.py          # SQLite operations
│       │   ├── vector_store.py      # ChromaDB operations
│       │   ├── llm_client.py        # LLM abstraction layer
│       │   └── models.py            # Pydantic data models
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── base.py              # BaseAgent interface
│       │   ├── collector.py         # News collection agent
│       │   ├── clusterer.py         # Clustering + NER agent
│       │   ├── scenario_generator.py # Scenario generation agent
│       │   └── impact_assessor.py   # Impact assessment agent
│       ├── sources/
│       │   ├── __init__.py
│       │   ├── guardian.py          # Guardian API client
│       │   ├── newsapi.py           # NewsAPI client
│       │   ├── gnews.py             # GNews client
│       │   └── rss.py               # RSS feed parser
│       ├── analysis/
│       │   ├── __init__.py
│       │   ├── embeddings.py        # Embedding generation
│       │   ├── clustering.py        # UMAP + HDBSCAN pipeline
│       │   ├── entities.py          # Entity extraction
│       │   └── relationships.py     # Inter-cluster relationship detection
│       └── reporting/
│           ├── __init__.py
│           ├── generator.py         # Report generation
│           └── templates/
│               └── daily_report.html
├── data/                            # Runtime data (gitignored)
│   ├── news.db                      # SQLite database
│   ├── chromadb/                    # ChromaDB persistent storage
│   └── reports/                     # Generated reports
└── tests/
    ├── __init__.py
    ├── test_collector.py
    ├── test_clusterer.py
    ├── test_scenario_generator.py
    ├── test_impact_assessor.py
    └── test_time_manager.py
```

---

## 10. Configuration

```yaml
# config/settings.yaml
system:
  rolling_window_days: 30
  decay_rate: 0.05
  daily_run_time: "06:00"
  max_articles_per_source_per_day: 500

news_sources:
  guardian:
    enabled: true
    api_key: "${GUARDIAN_API_KEY}"
    sections: ["politics", "business", "world"]
    page_size: 50
  newsapi:
    enabled: true
    api_key: "${NEWSAPI_KEY}"
    categories: ["business", "general", "politics"]
    countries: ["gb", "us"]
  gnews:
    enabled: false
    api_key: "${GNEWS_API_KEY}"
    topics: ["world", "business", "nation"]
  rss:
    enabled: true
    feeds:
      - name: "BBC News - World"
        url: "http://feeds.bbci.co.uk/news/world/rss.xml"
        category: "international"
      - name: "BBC News - Business"
        url: "http://feeds.bbci.co.uk/news/business/rss.xml"
        category: "business"
      - name: "BBC News - UK Politics"
        url: "http://feeds.bbci.co.uk/news/politics/rss.xml"
        category: "uk_politics"
      - name: "Reuters - World"
        url: "https://www.reutersagency.com/feed/?best-topics=political-general"
        category: "international"

embeddings:
  model: "all-MiniLM-L6-v2"
  dimension: 384
  batch_size: 64

clustering:
  umap:
    n_neighbors: 15
    n_components: 10
    min_dist: 0.0
    metric: "cosine"
  hdbscan:
    min_cluster_size: 5
    min_samples: 3
    metric: "euclidean"
    cluster_selection_method: "eom"

llm:
  provider: "anthropic"
  model: "claude-sonnet-4-20250514"
  max_tokens: 4096
  temperature: 0.3

companies:
  markets: ["UK", "US"]
  uk_index: "FTSE350"
  us_index: "SP500"

database:
  sqlite_path: "data/news.db"
  chromadb_path: "data/chromadb"
  reports_path: "data/reports"
```

---

## 11. Key Design Decisions

### 11.1 Why Not a Full Agent Framework?

The news analysis pipeline is fundamentally **sequential with shared state** — each stage depends on the previous one's output. This is a data processing pipeline, not a conversational agent or open-ended reasoning task. The LLM is a tool used by agents for specific tasks (summarisation, scenario generation, impact reasoning), not the orchestrator.

A custom orchestrator with plain Python classes gives us:
- **Predictability**: No framework magic, easy to debug
- **Testability**: Each agent is unit-testable with mock data
- **Performance**: No overhead from agent communication protocols
- **Flexibility**: Easy to add/remove agents, change pipeline order

### 11.2 Why ChromaDB Over FAISS?

For our scale (~15,000 articles/month, ~500 clusters), ChromaDB's built-in persistence, metadata filtering, and simpler API outweigh FAISS's raw speed advantage. We're querying hundreds of vectors, not millions.

### 11.3 Why HDBSCAN Over K-Means?

News clusters are organic — we don't know how many topics will emerge each day. HDBSCAN discovers clusters of varying density without requiring a pre-set k, and its noise handling prevents forced assignment of unrelated articles.

### 11.4 Why Exponential Decay Over Hard Cutoff?

A hard 30-day cutoff creates a cliff edge where articles abruptly disappear. Exponential decay gradually reduces influence, so a fading story naturally loses weight in clustering and scenario generation before it expires entirely.

---

## 12. Scaling Path

If the system outgrows single-machine operation:

1. **SQLite → PostgreSQL**: Drop-in replacement for the relational layer
2. **ChromaDB → Qdrant**: Scalable vector search with filtering
3. **Custom orchestrator → LangGraph**: If workflow complexity grows (conditional paths, human-in-the-loop)
4. **all-MiniLM-L6-v2 → BGE-M3**: Higher-quality embeddings, multilingual support
5. **APScheduler → Celery**: Distributed task execution
6. **Single daily run → Streaming**: Continuous collection with periodic re-clustering
