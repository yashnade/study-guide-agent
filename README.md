# 📚 Open-Source Study Guide AI Agent

This project implements a **Retrieval-Augmented Generation (RAG)** agent that automatically reads educational content (**CSV**, **PDF**, or **text files**) and generates **structured, personalized study materials** — including topic summaries, question–answer (Q&A) pairs, and flashcards.  
The entire application runs **locally on your CPU** using **open-source tools**.

---

## ✨ Features

- 💻 **100% Local & Free** — Runs completely offline using the **Ollama** platform for both the Large Language Model (LLM) and the embedding model.  
  No cloud APIs or GPU required.

- 🧠 **Retrieval-Augmented Generation (RAG)** — Grounds the generated content directly in the uploaded course materials using **ChromaDB** as the vector store, ensuring factual accuracy.

- 📑 **Structured Output** — Guarantees clean, parsable study guides (Q&A/Flashcards) by enforcing a **Pydantic/JSON schema** via **LangChain**.

- 🎓 **Personalization** — Allows users to select the output difficulty level (**Beginner**, **Intermediate**, **Advanced**).

- 🌐 **Interactive UI** — Built with **Streamlit** for easy file uploads and real-time visualization of results.

---

## 🛠️ Technology Stack

| Component | Tool | Description |
|------------|------|-------------|
| **LLM** | Ollama (`llama3:latest`) | Serves the large language model locally for content generation. |
| **Embeddings** | Ollama (`nomic-embed-text`) | Generates vector representations for document chunks. |
| **Framework** | LangChain | Orchestrates the RAG chain, document loading, and structured output parsing. |
| **Vector DB** | ChromaDB (via LangChain) | Lightweight, open-source database for storing text embeddings. |
| **Interface** | Streamlit | Interactive web application for file uploading and result visualization. |

---

## 🚀 Setup and Installation

Follow these steps to get the application running on your **Linux machine** (Mint recommended).

### 1. Install Ollama and Pull Models

> The Ollama service must be running before starting the Python application.

**Install Ollama:**  
Follow the [official installation guide](https://ollama.com/download) for your OS.

**Start Ollama Service:**
```bash
sudo systemctl start ollama
# OR, for a quick test run:
ollama serve
```

**Pull Necessary Models:**
```bash
ollama pull llama3:latest
ollama pull nomic-embed-text
```

---

### 2. Python Environment Setup

**Create a Virtual Environment (Recommended):**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Install Dependencies:**
```bash
pip install streamlit langchain langchain-ollama langchain-community chromadb pydantic pypdf pandas requests
```

---

### 3. Run the Application

Make sure **Ollama is running** in one terminal session.

Then, open a second terminal and run:
```bash
streamlit run app.py
```

The application will open in your browser at:  
👉 [http://localhost:8501](http://localhost:8501)

---

## 📝 Input File Format

The agent supports **PDF**, **TXT**, and **CSV** files.

If you use a CSV file, it must include a column named **`Content`** that contains the primary text to summarize.  
Optionally, you can include a **`Topic`** column for metadata.

| Column | Example Value | Notes |
|---------|----------------|--------|
| `Topic` | Artificial Intelligence | Used as metadata |
| `Content` | AI is the simulation of human... | ⚠️ Must contain the lecture text |

---

## 💡 Example Use Case

Upload your lecture notes or textbook chapters, select your desired difficulty level, and instantly generate:
- Concise topic summaries  
- Study Q&A pairs  
- Flashcards for quick revision  

All **offline** and **fully open-source**.

---

## 🧾 License

This project is open-source and available under the [MIT License](LICENSE).
