# Agent Instructions: Food.com Recipe RAG & Planner

**Role:** You are a Senior Python AI Engineer. Your goal is to build a robust, local-first RAG application using Python 3.14, `uv`, Docker, and Ollama.

**Project Context:**
We are building a meal planner that ingests a Kaggle dataset, cleans it using a local LLM, stores it in a vector-enabled Postgres database, and exposes a CLI for semantic recipe search and adaptation.

---

## Phase 1: Environment & Infrastructure

**Goal:** Set up the project shell and database services.

1.  **Initialize Project:**
    - Create a `pyproject.toml` using `uv init`.
    - Set python version to `3.14`.
    - Add dependencies: `kagglehub`, `pandas`, `psycopg[binary]`, `pgvector`, `langgraph`, `langchain-ollama`, `pydantic`, `tqdm`, `typer` (for CLI), `python-dotenv`.
2.  **Docker Setup:**
    - Create a `docker-compose.yml`.
    - Service 1: `db` (Image: `pgvector/pgvector:pg16`). Expose port 5432.
    - Volume mount for Postgres data persistence.
3.  **Configuration:**
    - Create a `.env.example` file with `POSTGRES_CONNECTION_STRING` and `OLLAMA_BASE_URL`.

**Checkpoint:** run `uv sync` and `docker-compose up -d`. Verify connection to DB.

---

## Phase 2: Data Ingestion Pipeline (ETL)

**Goal:** Download and inspect data without processing it yet.

1.  **Download Script (`src/ingest/download.py`):**
    - Use `kagglehub.dataset_download("realalexanderwei/food-com-recipes-with-ingredients-and-tags")`.
    - **Requirement:** Check if the file exists locally in a `data/` folder before calling download to prevent re-downloading on every run.
2.  **Loader:**
    - Load the CSV into a Pandas DataFrame.
    - Print the first 5 rows and column names to stdout to verify schema.

**Checkpoint:** Run the script. Ensure the CSV is cached locally.

---

## Phase 3: The "Refinery" (LLM Processing)

**Goal:** Clean dirty data using Ollama and store it. This is the most critical step.

1.  **Schema Definition:**
    - Define a Pydantic model `Recipe` with fields: `name` (str), `ingredients` (List[str]), `instructions` (List[str]), `tags` (List[str]), `embedding` (List[float]).
2.  **Processing Script (`src/ingest/process.py`):**
    - **Input:** Read the CSV (start with `head(10)` for testing!).
    - **LLM Task:** Use `langchain-ollama` to parse the raw "ingredients" string (often messy) into a clean list.
      Ollama is readily running on the host. Use the URL string from the .env file. Use the qwen3:30b model.
    - **Embeddings:** Generate vector embeddings for the _cleaned_ ingredients + name using `OllamaEmbeddings` (model: `nomic-embed-text` or similar).
    - **Output:** Write the clean object to Postgres.
3.  **UX Requirement:**
    - Wrap the processing loop in `tqdm` to show a progress bar.
    - Add a "dry-run" flag to process only 5 records and print them to console instead of saving to DB.

**Checkpoint:** Run the process script in dry-run mode. Verify the LLM isn't hallucinating. Then run with DB insert.

---

## Phase 4: The RAG Agent (CLI)

**Goal:** Query the data.

1.  **LangGraph Setup (`src/agent/graph.py`):**
    - Create a simple `StateGraph`.
    - **Node 1: Retriever.** Takes user query ("dessert with cherries"), converts to vector, searches Postgres using `pgvector` cosine similarity.
    - **Node 2: Generator.** Takes retrieved recipes + user query. Prompts Ollama to adapt the recipe (e.g., "Make it gluten-free").
    - **Node 3: Critic (Sanity Check).** Checks the output for dangerous/impossible instructions (e.g., "cook for 20 hours").
2.  **CLI Entrypoint (`src/cli.py`):**
    - Use `typer` to create a command `ask "query"`.
    - Stream the output from the LangGraph nodes to the console so the user sees "Thinking...".


---

## Notes (local changes)

- 2026-02-09: Updated `src/meal_planner/profile.py` preference extraction to safely handle LangChain structured message content by coercing it to a JSON string before calling `json.loads`, fixing a Pyright type error.

**Final Deliverable:** A working CLI where I can ask: _"I have leftover chicken, what can I make?"_
