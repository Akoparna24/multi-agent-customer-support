# Multi-Agent Customer Support System

A production-ready, multi-agent AI customer support system built with LangGraph, Anthropic Claude, and Weaviate. Multiple specialist AI agents work together to handle customer tickets — each searching only its own domain's knowledge — with automatic escalation to human reviewers when confidence is low. The whole system runs locally with one `docker compose up`.

> The knowledge base is sample data for a fictional company, "CloudNest".

---

## Live Demo

| Interface | URL |
|---|---|
| Customer Chat | https://multi-agent-customer-support-7t4g9vtsbi6hajcawpl2f5.streamlit.app |
| Staff Panel | https://multi-agent-customer-support-7t4g9vtsbi6hajcawpl2f5.streamlit.app/staff_panel |

**Staff Panel Demo Credentials:**
- Username: `demo` | Password: `demo123`

---

## What Makes This Unique

Most AI support systems use a single agent to handle everything. This system uses a **supervisor pattern** with domain-specialist agents — each searching only its own domain's documents:

| Feature | Standard Chatbot | This System |
|---|---|---|
| Single agent | ✅ | ❌ |
| Domain specialist agents | ❌ | ✅ 3 agents |
| Domain-filtered knowledge search | ❌ | ✅ per agent |
| Confidence scoring | ❌ | ✅ |
| Human escalation | ❌ | ✅ automatic |
| Cloud database for tickets | ❌ | ✅ Supabase |
| Staff authentication | ❌ | ✅ |
| Measured accuracy (eval set) | ❌ | ✅ 250-ticket test set |
| One-command local setup | ❌ | ✅ Docker Compose |

---

## Architecture

```
Customer sends a ticket
        │
        ▼
┌─────────────────────┐
│   Supervisor Agent  │  ← Anthropic Claude classifies ticket
│   (LangGraph node)  │    billing / technical / general
└────────┬────────────┘
         │
   ┌─────┴──────┬──────────┐
   ▼            ▼          ▼
Billing      Technical   General
Agent         Agent       Agent
   │            │          │
   ▼            ▼          ▼
Weaviate     Weaviate   Weaviate
(billing     (tech      (general
 docs)        docs)      docs)
   │
   ▼
Confidence check
   │
   ├── High confidence → Answer customer
   └── Low confidence → Escalate to human
                              │
                              ▼
                         Supabase DB
                    (stores escalated tickets)
                              │
                              ▼
                       Staff Panel UI
                    (review & resolve)
```

---

## LangGraph State Graph

```
START
  ↓
supervisor_node     ← classifies ticket category
  ↓
(conditional edge)
  ↓
billing_node / technical_node / general_node
  ↓
(conditional edge — confident or escalate?)
  ↓
answer customer / escalation_node
  ↓
END
```

---

## Tech Stack

| Component | Tool | Purpose |
|---|---|---|
| Agent orchestration | LangGraph | State graph, conditional routing, supervisor pattern |
| LLM | Anthropic Claude (Haiku) | Ticket classification, answer generation, confidence scoring |
| Knowledge base | Weaviate (Cloud or local Docker) | Vector search over domain-specific support documents |
| Embeddings | sentence-transformers | Local CPU-based embeddings (all-MiniLM-L6-v2) |
| Escalation storage | Supabase (PostgreSQL) | Cloud database for escalated tickets |
| Customer UI | Streamlit | Chat interface with conversation memory |
| Staff UI | Streamlit + streamlit-authenticator | Authenticated staff panel for ticket review |
| Containers | Docker + Docker Compose | Weaviate, seed job and app started together with one command |
| Deployment | Streamlit Cloud | Free public deployment |

**100% Free APIs and hosting**

---

## 💬 Example Queries to Try

### Billing Questions
- "My payment failed yesterday"
- "I want to request a refund for my purchase"
- "My subscription was charged twice this month"
- "What payment methods do you accept?"
- "How do I get an invoice for my purchase?"

### Technical Questions
- "The app keeps crashing when I open it"
- "I am getting error code 500"
- "I cannot log into my account"
- "The app is running very slowly"
- "How do I update the app to the latest version?"

### General Questions
- "What are your customer support working hours?"
- "How do I contact support?"
- "How do I delete my account?"
- "Where is your company located?"

### Escalation Test
- "I need to cancel my enterprise contract and get a full refund for 3 years"
- "Someone hacked my account and deleted all my data"

> These last two will be escalated to the human reviewer since the knowledge base does not have enough information to answer them confidently. Check the Staff Panel to see them appear!

---

## Getting Started

### Prerequisites
- Python 3.10+
- Free [Anthropic API key](https://console.anthropic.com)
- Free [Weaviate Cloud](https://console.weaviate.cloud) cluster, **or** Docker (runs Weaviate locally)
- Free [Supabase](https://supabase.com) project

### Installation

```bash
# Clone the repo
git clone https://github.com/Akoparna24/multi-agent-customer-support.git
cd multi-agent-customer-support

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### Setup

**1. Create `.env` file:**
```
ANTHROPIC_API_KEY=your_anthropic_key
WEAVIATE_URL=your_weaviate_cluster_url
WEAVIATE_API_KEY=your_weaviate_api_key
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_secret_key
```

**2. Create Supabase table:**
```sql
CREATE TABLE escalated_tickets (
    id          TEXT PRIMARY KEY,
    ticket      TEXT NOT NULL,
    domain      TEXT NOT NULL,
    reason      TEXT,
    context     TEXT,
    status      TEXT DEFAULT 'pending',
    timestamp   TEXT NOT NULL
);
```

**3. Set up knowledge base:**
```bash
python scripts/seed_knowledge_base.py
```
Loads the FAQ files into Weaviate. Safe to run again: it skips loading if the data is already there.

**4. Run the app:**
```bash
streamlit run app.py
```

### Or run everything with Docker Compose

Runs the whole system locally: Weaviate, a one-time job that loads the
knowledge base, and the Streamlit app. No Weaviate Cloud account needed.

1. Create the `.env` file (step 1) and the Supabase table (step 2) above.
   Use no quotes around values in `.env`.
2. Start everything:
   ```bash
   docker compose up --build
   ```
3. Open http://localhost:8501

Compose starts the services in order: Weaviate first (it waits until a health
check passes), then the seed job, then the app once seeding has succeeded.
Data is kept in the `weaviate-data` volume between restarts.

---

## 📊 Evaluation

The ticket classifier is measured on a fixed test set of 250 labelled tickets
(`evals/data/test_set.csv`), including typos, Hinglish, very short and
multi-issue messages.

| Metric | Claude Haiku 4.5, prompt v1 | Claude Haiku 4.5, prompt v2 (rules) | Fine-tuned Qwen3.5-0.8B + LoRA |
|---|---|---|---|
| Accuracy | 95.6% | **97.6%** | 96.4% |
| Easy tickets | 98.4% | **98.9%** | 97.3% |
| Hard tickets | 88.1% | **94.0%** | **94.0%** |
| Median latency | 717 ms (API) | 642 ms (API) | **157 ms** (GPU) |
| Cost per 1,000 tickets | $0.15 | $0.32 | **No API cost** |

Adding the routing rules matters most: both the better prompt and fine-tuning lift
hard-ticket accuracy from 88% to 94%. The fine-tuned model is close in accuracy
and runs on my own hardware with no per-request API cost.

- Fine-tuned model and card: [Akoparna24/cloudnest-ticket-classifier-qwen3.5-0.8b-lora](https://huggingface.co/Akoparna24/cloudnest-ticket-classifier-qwen3.5-0.8b-lora)
- Baseline: `python evals/run_baseline.py --runs 3` (add `--prompt v2` for the rules version)
- Error analysis: [`evals/BASELINE_NOTES.md`](evals/BASELINE_NOTES.md)

---

## How It Works

### Customer Flow
1. Customer types a support ticket in the chat
2. Anthropic Claude first checks if it is a genuine ticket or casual message
3. If genuine, supervisor agent classifies it into billing / technical / general
4. Specialist agent searches Weaviate for relevant knowledge
5. Claude generates a grounded answer with a confidence score
6. If confidence > 0.5 → customer gets the answer
7. If confidence < 0.5 → ticket escalated to human reviewer

### Staff Flow
1. Staff logs into the Staff Panel with credentials
2. Views all pending escalated tickets
3. Reviews ticket details and context
4. Clicks Resolve to close the ticket

---

## Project Structure

```
multi_agent_customer_support/
├── src/
│   ├── config.py           # Centralized secret management
│   ├── knowledge_base.py   # Weaviate setup and document ingestion
│   ├── agents.py           # Specialist agents + LangGraph nodes
│   ├── supervisor.py       # Supervisor agent + classification
│   ├── graph.py            # LangGraph graph assembly
│   └── escalation.py       # Supabase escalation handler
├── pages/
│   └── staff_panel.py      # Authenticated staff UI
├── scripts/
│   └── seed_knowledge_base.py  # Loads FAQs into Weaviate (skips if loaded)
├── evals/                  # 250-ticket test set + baseline evaluation
├── data/
│   ├── billing_docs/       # Billing FAQ documents
│   ├── tech_docs/          # Technical support documents
│   └── general_docs/       # General FAQ documents
├── app.py                  # Customer chat UI
├── Dockerfile              # App container
├── docker-compose.yml      # Weaviate + seed job + app
├── .dockerignore
├── requirements.txt        # Pinned dependencies
└── .env                    # API keys (never pushed to GitHub)
```

---

## Technical Highlights

- Implemented **LangGraph supervisor pattern** to orchestrate domain-specialist agents with conditional routing based on ticket classification
- Designed **domain-filtered Weaviate vector search** per agent — billing agent only searches billing docs, preventing cross-domain retrieval noise
- Built **confidence-based human-in-the-loop escalation** — agents self-assess and route to human reviewers rather than hallucinating low-confidence answers
- Used **Anthropic Claude** for semantic ticket pre-classification, specialist answer generation, and casual message detection in a single pipeline
- Integrated **Supabase PostgreSQL** as a cloud-persistent escalation queue — handles concurrent writes from multiple users without data loss
- Built **role-based UI** with streamlit-authenticator — separate customer chat and authenticated staff panel
- Implemented **conversation memory** by passing chat history as context to each graph invocation
- Built an **evaluation set of 250 labelled tickets** (including tickets rewritten by hand in a casual, angry style) and measured the Claude classifier baseline: 95.6% accuracy, 717 ms median latency, $0.15 per 1,000 tickets
- **Containerized with Docker Compose** — local Weaviate with health checks, an idempotent seed job, and the app, started in dependency order with one command

---

## Security

- API keys stored as Streamlit Cloud secrets or in `.env` — never hardcoded, and never copied into Docker images (`.dockerignore`)
- Containers run as a non-root user
- Staff panel protected with username and password authentication
- `.env` file excluded from GitHub via `.gitignore`
- Supabase RLS can be enabled for row-level data isolation

---

## License

MIT License — free to use and modify.