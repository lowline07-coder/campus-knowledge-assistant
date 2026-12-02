# 🎓 Campus Knowledge Assistant

> A chatbot that reads a PDF document and answers questions about it, using only what the document says.

---

## Table of Contents
1. [What is this project?](#1-what-is-this-project)
2. [The problem it solves](#2-the-problem-it-solves)
3. [Key concepts (RAG explained simply)](#3-key-concepts-rag-explained-simply)
4. [Tech stack](#4-tech-stack)
5. [Project structure](#5-project-structure)
6. [The sample document](#6-the-sample-document)
7. [How it works: step by step](#7-how-it-works-step-by-step)
8. [Code walkthrough of `main.py`](#8-code-walkthrough-of-mainpy)
9. [A worked example](#9-a-worked-example)
10. [Design decisions](#10-design-decisions)
11. [Setup and running](#11-setup-and-running)
12. [Using the app](#12-using-the-app)
13. [Configuration reference](#13-configuration-reference)
14. [Limitations](#14-limitations)
15. [Troubleshooting](#15-troubleshooting)
16. [Future improvements](#16-future-improvements)

---

## 1. What is this project?

**Campus Knowledge Assistant** is a web app where you ask questions in plain English and get answers taken directly from a PDF, such as a student handbook. It also tells you **which page** the answer came from, so you can verify it.

It is a **Retrieval-Augmented Generation (RAG)** application. Instead of letting an AI model answer from its general memory, the app first *finds* the relevant parts of your document and then asks the model to answer *using only those parts*.

If the document does not contain the answer (for example, "What is the tuition fee?"), the assistant is instructed to say that the information was not found rather than make something up.

## 2. The problem it solves

Large language models (LLMs) are fluent but have two weaknesses for document questions:

| Problem | What happens | How this project handles it |
|---|---|---|
| They don't know your document | The model has never seen your handbook | The PDF is split up, indexed, and the relevant pieces are given to the model with each question |
| They can hallucinate | The model may confidently invent rules, dates or fees | The prompt forces answers from the provided text only, with an explicit "not found" fallback |
| Answers can't be verified | No way to tell where a claim came from | Page numbers and the retrieved passages are shown next to each answer |

## 3. Key concepts (RAG explained simply)

- **Chunk:** a small piece of the document (here ~1000 characters). Whole PDFs are too large to hand to a model every time, so we cut them into pieces.
- **Embedding:** a list of numbers that represents the *meaning* of a piece of text. Texts with similar meaning get similar numbers, even with different wording ("absent from exam" ≈ "missed an examination").
- **Vector store (ChromaDB):** a database that stores chunk embeddings and can quickly find the ones closest in meaning to a question.
- **Retrieval:** embedding the user's question and fetching the closest chunks from the vector store.
- **Generation:** the LLM writes the final answer using the question plus the retrieved chunks.
- **Grounding:** forcing the answer to rely on the supplied text, which reduces hallucination.

## 4. Tech stack

| Layer | Technology | Role |
|---|---|---|
| Web UI | **Streamlit** | Chat interface, sidebar, streaming output |
| Framework | **LangChain** | Glue between loader, splitter, embeddings, vector store, LLM, prompt |
| PDF loading | **PyPDFLoader** (`pypdf`) | Extracts text page by page, keeps page numbers as metadata |
| Chunking | **RecursiveCharacterTextSplitter** | Splits text at natural boundaries (paragraphs, lines, sentences) |
| Embeddings | **sentence-transformers/all-MiniLM-L6-v2** | Turns text into vectors; runs locally on CPU |
| Vector DB | **ChromaDB** | Stores vectors, performs similarity search (in-memory) |
| LLM | **openai/gpt-oss-20b on Groq** | Generates the final answer, streamed |
| Config | **python-dotenv** | Loads the API key from `.env` |

## 5. Project structure

```
campus-knowledge-assistant/
│
├── main.py             # The whole application (UI + RAG pipeline)
├── information.pdf     # Default document (fictional sample handbook)
├── requirements.txt    # Python dependencies
├── .env.example        # Template: copy to .env and add your Groq key
├── .gitignore          # Keeps secrets, caches and virtualenv out of git
└── README.md           # This file
```

**Runtime files (created automatically, not committed):** `.env` (your key), `venv/` (virtual environment), `__pycache__/`.

What each file does:

| File | Purpose |
|---|---|
| `main.py` | Single-file Streamlit app. Contains page setup, styling, the prompt, document processing, retrieval, LLM call and chat UI |
| `information.pdf` | Loaded automatically if no PDF is uploaded. Replaceable with any text-based PDF |
| `requirements.txt` | Installs everything needed with `pip install -r requirements.txt` |
| `.env.example` | Shows the one variable needed: `GROQ_API_KEY` |

## 6. The sample document

`information.pdf` is a **fictional** 11-page college handbook created for testing RAG systems. None of its rules are real.

| Page | Section | Contents |
|---|---|---|
| 1 | Introduction | Purpose of the document and how to use it |
| 2 | Academic structure | Calendar, course registration, credits, timetable changes |
| 3 | Attendance and conduct | 75% illustrative threshold, calculation, incorrect records, leave |
| 4 | Internal assessment | Assignments, late submission, missed assessments, academic integrity |
| 5 | Examinations and discipline | Rules before/during exams, misconduct, absence, result queries |
| 6 | Student services | Mentors, library, labs, IT support, raising concerns |
| 7 | Placement cell | Registration, eligibility, selection, preparation, interviews |
| 8 | Offers and internships | Reviewing offers, internships, resumes, confidentiality |
| 9 | FAQs | Ten common questions with answers |
| 10 | Quick reference | Who-to-contact table, checklist, and a list of what is **not** in the document |
| 11 | Testing guide | Suggested factual, multi-section and missing-information questions |

Page 10 explicitly lists what the handbook does **not** contain (real dates, fees, phone numbers, named contacts). This is what lets you test whether the assistant correctly says "not found".

## 7. How it works: step by step

The pipeline has two phases: **indexing** (once per document) and **answering** (every question).

```
 ┌────────────────────── PHASE 1: INDEXING (once per PDF) ──────────────────────┐
 │                                                                               │
 │  PDF ──► PyPDFLoader ──► Splitter ──► Embedding model ──► ChromaDB           │
 │          (text + page)   (1000/200)   (MiniLM, 384-dim)   (in-memory)        │
 └───────────────────────────────────────────────────────────────────────────────┘

 ┌────────────────────── PHASE 2: ANSWERING (each question) ────────────────────┐
 │                                                                               │
 │  Question ─► Embed ─► Search top 3 ─► Sort by distance ─► Build prompt        │
 │                                                              │                │
 │   Chat history (last 6 messages) ───────────────────────────┤                │
 │                                                              ▼                │
 │                         Answer + page source  ◄── Groq LLM (streamed)         │
 └───────────────────────────────────────────────────────────────────────────────┘
```

### Phase 1: Indexing
1. **Load.** `PyPDFLoader` reads the PDF and returns one document per page, each tagged with its page index.
2. **Split.** `RecursiveCharacterTextSplitter` cuts the pages into chunks of up to **1000 characters** with **200 characters of overlap**. The overlap prevents a sentence at a chunk boundary from losing its context.
3. **Embed.** Each chunk is converted to a 384-dimension vector by `all-MiniLM-L6-v2`.
4. **Store.** Vectors, text and metadata (including page number) go into a Chroma collection named from the file's hash, so each document gets its own collection.

This is cached, so changing a slider or asking a new question does not re-process the PDF.

### Phase 2: Answering
1. **Embed the question** with the same model.
2. **Retrieve** the 3 chunks with the smallest distance to the question vector.
3. **Rank** them so **Passage 1** is the closest (most relevant).
4. **Build the prompt** from rules + chat history + the ranked passages + the question.
5. **Generate.** The LLM streams the answer into the chat.
6. **Show sources.** The page and match score of the best passage appear as a chip, with an expandable list of all 3 passages.

## 8. Code walkthrough of `main.py`

The file reads top to bottom in these blocks:

| Block | What it does |
|---|---|
| **Imports and constants** | Loads libraries and sets `DEFAULT_PDF`, `MODEL_NAME`, `EMBED_MODEL` |
| **Page config + CSS** | Sets the page title/layout and injects a dark theme: gradient hero banner, chat bubbles, source "chips" |
| **`PROMPT`** | The instructions given to the LLM (see below) |
| **`load_embeddings()`** | Loads the embedding model once and caches it (`@st.cache_resource`) |
| **`build_vector_store()`** | Load PDF → split → embed → store in Chroma. Cached per file, returns the store, page count and chunk count |
| **`get_llm()`** | Creates the Groq chat model with the chosen temperature |
| **`format_history()`** | Turns the last 6 chat messages into plain text for the prompt |
| **Session state** | `st.session_state.messages` holds the conversation across reruns |
| **Sidebar** | API key input, PDF upload, temperature slider, sources toggle, clear-chat button |
| **Header + guards** | Hero banner; stops with a clear message if there is no API key or no PDF |
| **Document change check** | If a different PDF is loaded (detected by MD5 hash), the chat is cleared |
| **Chat history display** | Re-draws earlier messages and their source chips |
| **Chat input handler** | The core loop: retrieve, rank, build prompt, stream answer, show sources, save to history |

### The prompt (the "grounding" rules)

The prompt tells the model to:
1. Give clear, simple, well-structured answers.
2. Answer **only** from the provided context.
3. Never make up information.
4. Say the answer **was not found** if it is missing.
5. Avoid unnecessary technical details.
6. Use chat history **only** to understand follow-ups ("and how is it calculated?").
7. Treat **Passage 1 as the main source**, using the others only if Passage 1 lacks the answer.
8. Give **one final answer** without comparing passages.

### Retrieval and scoring details
- `similarity_search_with_score` returns each chunk with a **distance**, where *lower means more similar*.
- Results are sorted ascending so the best match comes first.
- The displayed "Match %" is `100 / (1 + distance)`. It is a friendly relative indicator, **not** a true probability or accuracy figure.
- PDF page numbers are stored 0-based, so the app adds 1 for display.

### API key lookup
The app checks `.env`/environment first, then Streamlit secrets. Anything typed in the sidebar field overrides both.

## 9. A worked example

**Question:** *"What is the illustrative attendance threshold?"*

1. The question is embedded into a vector.
2. Chroma returns the 3 closest chunks. The best is expected to be the page 3 chunk from section *2.1 Illustrative attendance threshold*, followed by related attendance or FAQ text.
3. The prompt sent to the model contains:
   ```
   [Passage 1 | Page 3]  ...the illustrative minimum attendance requirement is 75% in each course...
   [Passage 2 | Page 9]  ...Q2. What is the illustrative attendance threshold...
   [Passage 3 | Page 3]  ...
   ```
4. The model streams an answer such as: *"The sample threshold is 75% attendance in each course, calculated separately per course."*
5. The UI shows `🏆 Best match • Page 3 • <score>%`, and the expander lists all three passages.

**Follow-up:** *"How is it calculated?"* The last messages are included as history, so "it" is understood to mean attendance, and the retrieved passage covers the calculation (sessions attended ÷ sessions held × 100).

**Missing information:** *"What is the semester tuition fee?"* No retrieved passage contains a fee, so the model should reply that the information was not found in the documents.

## 10. Design decisions

| Decision | Reason |
|---|---|
| **Chunk size 1000 / overlap 200** | Large enough to hold a full policy paragraph, small enough for precise retrieval; overlap protects boundaries |
| **Top 3 retrieved, Passage 1 prioritised** | Gives the model backup context but keeps the answer focused on the best match |
| **Temperature 0.0 default** | Deterministic, factual answers suit document Q&A |
| **Local embeddings (MiniLM)** | Free, no API key, fast on CPU |
| **Groq for the LLM** | Very fast inference, which makes streaming feel instant |
| **In-memory Chroma, collection per file hash** | No database setup; re-uploading the same file reuses the cache, a new file gets a fresh collection |
| **Chat reset on document change** | Prevents answers about the old PDF leaking into the new one |
| **Streaming output** | Users see the answer immediately instead of waiting |
| **Single-file app** | Easy to read, run and deploy for a learning/demo project |

## 11. Setup and running

**Prerequisites:** Python 3.10+, a free [Groq API key](https://console.groq.com).

```bash
# 1. Get the code
git clone https://github.com/<your-username>/campus-knowledge-assistant.git
cd campus-knowledge-assistant

# 2. Virtual environment
python -m venv venv
source venv/bin/activate         # macOS/Linux
venv\Scripts\activate            # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env             # Windows: copy .env.example .env
#   edit .env  ->  GROQ_API_KEY=gsk_xxxxxxxx

# 5. Run
streamlit run main.py
```

Open `http://localhost:8501`. The first start downloads the embedding model (a one-time delay).

## 12. Using the app

1. **Choose a document:** the default `information.pdf` loads automatically, or upload your own in the sidebar.
2. **Ask a question** in the chat box at the bottom.
3. **Read the answer** as it streams in.
4. **Verify:** check the source chip, and open *"Top 3 retrieved passages"* to see the supporting text.
5. **Adjust** temperature, toggle sources, or clear the chat from the sidebar.

Questions to try:
- *What is the attendance threshold?*
- *Who do I contact if my attendance record is wrong?*
- *What should I do if I miss an exam?*
- *Does placement registration guarantee a job?*
- *How do I prepare for a placement drive?* (needs several sections)
- *What is the tuition fee?* (not in the document; should be declined)

## 13. Configuration reference

| Setting | Default | Location |
|---|---|---|
| LLM | `openai/gpt-oss-20b` | `MODEL_NAME` in `main.py` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | `EMBED_MODEL` in `main.py` |
| Default PDF | `information.pdf` | `DEFAULT_PDF` in `main.py` |
| Chunk size / overlap | 1000 / 200 | `build_vector_store()` |
| Passages retrieved | 3 | `top_k` in the sidebar block |
| History length | last 6 messages | `format_history(limit=6)` |
| Temperature | 0.0 | Sidebar slider |
| Show sources | On | Sidebar toggle |
| API key | `.env`, secrets, or sidebar | `GROQ_API_KEY` |

## 14. Limitations

- The bundled PDF is **fictional**; do not treat its content as real policy.
- **Text-based PDFs only.** Scanned images need OCR, which is not included.
- The vector store is **in-memory**: the document is re-indexed when the app restarts.
- Retrieval can occasionally pick an irrelevant chunk, so check the shown passages for important answers.
- Answers that need information spread across many pages may be incomplete, since only 3 passages are retrieved.
- The "Match %" is a relative indicator, not a measure of correctness.
- Only one document is active at a time.

## 15. Troubleshooting

| Problem | Solution |
|---|---|
| "Groq API key not found" | Set `GROQ_API_KEY` in `.env` or paste it into the sidebar |
| Slow first launch | The embedding model is downloading; subsequent runs are fast |
| `ModuleNotFoundError` | Activate the virtualenv and run `pip install -r requirements.txt` |
| API / model error | Confirm `MODEL_NAME` is available on your Groq account and your key is valid |
| Warning: upload a PDF | `information.pdf` is missing from the project folder; upload one in the sidebar |
| Wrong or vague answers | Increase passages retrieved, tune chunk size, or check the shown passages for relevance |

## 16. Future improvements

- Persistent vector store to avoid re-indexing on restart
- Multiple documents at once
- OCR support for scanned PDFs
- Hybrid search (keyword + semantic) and re-ranking
- Show the source filename and a highlighted excerpt
- Docker image and cloud deployment

---

**License:** MIT (add a `LICENSE` file when publishing)
