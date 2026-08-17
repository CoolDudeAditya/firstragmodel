# 📄 RAG Model — Retrieval-Augmented Generation with Gemini + FAISS

A simple yet powerful **Retrieval-Augmented Generation (RAG)** system built with:
- 🤖 **Google Gemini** — for natural language answer generation
- 🔍 **FAISS** — for fast vector similarity search
- 🦜 **LangChain** — for document loading, splitting, and retrieval pipelines
- 🎈 **Streamlit** — for an interactive web UI

Upload any PDF, process it into a searchable vector store, and ask questions — get accurate, context-grounded answers powered by Gemini.

---

## 🚀 Features

- 📥 Upload PDF documents directly through the UI
- ✂️ Automatic document chunking with LangChain text splitters
- 🔢 Sentence-transformer embeddings stored in a local FAISS vector store
- 💬 Natural language Q&A powered by Google Gemini
- 📚 View the exact source chunks used to generate each answer

---

## 🗂️ Project Structure

```
ragmodel/
├── app.py                  # Streamlit app entry point
├── src/
│   ├── loader.py           # PDF loading logic
│   ├── splitter.py         # Document chunking
│   ├── retriever.py        # FAISS vectorstore creation & retrieval
│   └── generator.py        # Gemini answer generation
├── tests/
│   └── test_rag.py         # Unit tests
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
└── .gitignore
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/cooldudeaditya/cooldudeaditya-ragmodel.git
cd cooldudeaditya-ragmodel
```

### 2. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

> Get your free API key at [Google AI Studio](https://aistudio.google.com/app/apikey)

---

## ▶️ Running the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## 🧪 Running Tests

```bash
python -m pytest tests/
```

---

## 📦 Tech Stack

| Library | Purpose |
|---|---|
| `streamlit` | Web UI |
| `langchain` + `langchain-community` | RAG pipeline |
| `langchain-google-genai` | Gemini integration |
| `faiss-cpu` | Vector similarity search |
| `sentence-transformers` | Text embeddings |
| `pypdf` | PDF parsing |
| `python-dotenv` | Env variable management |

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

> Built with ❤️ by [@cooldudeaditya](https://github.com/cooldudeaditya)
