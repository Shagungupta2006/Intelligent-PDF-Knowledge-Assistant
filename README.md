# Intelligent-PDF-Knowledge-Assistant
An AI-powered document assistant that summarizes documents, generates quizzes, and answers questions using local LLMs and semantic search.

# 🧠 Intelligent PDF Knowledge Assistant

An AI-powered document assistant that helps users understand and interact with their documents using Local LLMs, Natural Language Processing, and Semantic Search.

Upload your documents, generate summaries, create quizzes, and ask questions directly from your files.

## 🚀 Features

- 📄 **Multi-Format Support:** Upload PDF, DOCX, TXT, PPTX, XLSX, CSV, and MD files.
- 📝 **AI Summarization:** Generate concise summaries of uploaded documents.
- 💬 **Document Chat:** Ask questions and get answers based on document content.
- 🔍 **Semantic Search:** Find relevant information using vector embeddings and FAISS.
- 📚 **Quiz Generation:** Automatically generate MCQs and short-answer questions.
- 🎯 **Answer Evaluation:** Evaluate short answers using AI.
- 🔒 **Local AI Processing:** Uses Ollama to run language models locally.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend Programming |
| Streamlit | User Interface |
| Ollama | Local AI / LLM |
| Qwen 2.5 | Language Model |
| Sentence Transformers | Text Embeddings |
| FAISS | Vector Search |
| PyMuPDF | PDF Processing |
| python-docx | DOCX Processing |
| python-pptx | PPTX Processing |
| OpenPyXL | Excel Processing |

## 📂 Project Structure

```text
Intelligent-PDF-Knowledge-Assistant/
│
├── app.py
├── pdf_processor.py
├── text_chunker.py
├── vector_store.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── sample_documents/
    └── Add sample documents here (optional)
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Intelligent-PDF-Knowledge-Assistant.git
```

### 2. Navigate to the project folder

```bash
cd Intelligent-PDF-Knowledge-Assistant
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Install Ollama

Download Ollama:

https://ollama.com/download

Pull the required model:

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running before starting the application.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 💡 How to Use

1. Launch the application.
2. Upload your documents.
3. Click the processing button.
4. Generate an AI-powered summary.
5. Create quizzes from your documents.
6. Ask questions using the Chat feature.
7. Get answers based on the uploaded document content.

## 💻 System Requirements

- Python 3.10 or later
- 8 GB RAM recommended
- Ollama installed
- Internet connection for initial dependency and model downloads
- CPU-based execution supported

Performance depends on your hardware and document size.

## 🔐 Privacy

The language model runs locally through Ollama. Uploaded document content is processed by the application on the machine where it runs. Initial model and package downloads require internet access.

## 👩‍💻 Author

**Shagun Gupta**

B.Tech CSE (AI & ML) Student

- GitHub: https://github.com/Shagungupta2006
- LinkedIn: https://www.linkedin.com/in/shagun-gupta-065b68382/

## ⭐ Support

If you find this project useful, consider giving it a star ⭐ on GitHub.

---

**Built with Python, Streamlit, Ollama, and FAISS.**
