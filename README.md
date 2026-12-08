# LangChain Generative AI & RAG Workflows

Hands-on implementations and experiments built with **LangChain**, focusing on prompt orchestration, schema-validated outputs, composable chains/runnables, and Retrieval-Augmented Generation (RAG) pipelines.

---

## Key Highlights

- **Models & Prompts:** Reusable prompt templates, system instructions, and model wrappers.
- **Structured Outputs:** Pydantic-backed schemas and deterministic output parsing.
- **Chains & Runnables:** Modular LCEL workflows, sequential steps, and data transformations.
- **RAG Pipelines:** Document loading, text chunking, vector embeddings, retrievers, and grounded Q&A flows.
- **Mini Projects:** End-to-end scripts and prototypes combining retrieval, tool usage, and structured responses.

---

## Project Structure

```text
.
├── 01_models_and_prompts/
├── 02_structured_outputs/
├── 03_chains_and_runnables/
├── 04_rag_and_vectorstores/
├── 05_mini_projects/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/yusufkhan004/llm-rag-pipelines-langchain.git
cd llm-rag-pipelines-langchain
```

### 2. Create and Activate a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and add your API keys locally (`.env` is ignored by Git):

```bash
cp .env.example .env
```

Example `.env` entries:

```env
OPENAI_API_KEY=your_openai_api_key_here
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here
```

---

## Running the Code

Activate your virtual environment first, then run any module script or notebook from the repository root:

```bash
source .venv/bin/activate
python 01_models_and_prompts/<script_name>.py
```

Or launch Jupyter to explore notebooks interactively:

```bash
jupyter notebook
```

---

## Security & Best Practices

- Never commit `.env` files, API keys, or local credentials to version control.
- Keep sample inputs lightweight and reproducible so anyone cloning the repo can run examples quickly.