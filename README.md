# Custom RAG AI Chatbot (From Scratch)

## Project Overview
This project is a from-scratch implementation of a **Retrieval-Augmented Generation (RAG)** chatbot. Unlike most modern RAG tutorials that rely heavily on abstraction frameworks like LangChain or LlamaIndex, this project builds the entire pipeline manually. It implements custom document chunking, classical TF-IDF/SVD vectorization, FAISS similarity indexing, and sliding-window conversational memory, all hooked up to the Gemini Flash LLM.

<img width="1920" height="1080" alt="RC1" src="https://github.com/user-attachments/assets/183fff97-6494-436b-8b5a-7badc93a4ad1" />
<img width="1920" height="1080" alt="RC2" src="https://github.com/user-attachments/assets/76959c80-4071-490c-8b5d-c68cd770cdf8" />
<img width="1920" height="1080" alt="RC3" src="https://github.com/user-attachments/assets/089f1ee3-612a-41e1-8b6b-9d816081d3ba" />
<img width="1920" height="1080" alt="RC4" src="https://github.com/user-attachments/assets/78f6a717-387c-4cb2-81fa-a3df41e9ae91" />

## Problem Statement
Standard Large Language Models (LLMs) only know the information they were trained on. They cannot answer questions about proprietary, recent, or highly specific documents without hallucinating. Furthermore, simply pasting massive documents into a prompt exceeds context limits and degrades LLM reasoning.

## What is RAG?
**RAG (Retrieval-Augmented Generation)** solves this by giving the LLM a personalized search engine. 
1. **Retrieval**: When a user asks a question, the system mathematically searches through external documents to find the most relevant paragraphs.
2. **Augmentation**: It injects those paragraphs into the prompt alongside the user's question.
3. **Generation**: The LLM reads the injected paragraphs and generates a highly accurate, grounded answer.

## Architecture

```mermaid
graph TD
    A[Raw Documents] --> B[Document Loader]
    B --> C[Text Chunker]
    C --> D[TF-IDF Vectorizer]
    D --> E[Truncated SVD]
    E --> F[(FAISS Vector Index)]
    
    U[User Query] --> G[Query Vectorization]
    G --> F
    F -->|Top-K Chunks| H[Context Construction]
    
    M[Conversational Memory] --> H
    U --> H
    
    H --> I[Gemini Flash LLM]
    I --> J[Final Response]
    J --> M
```

## Tech Stack
* **Language:** Python
* **Frontend:** `streamlit`
* **Document Parsing:** `pypdf` (PDF text extraction) alongside UTF-8 `.txt` and `.md` parsing
* **Machine Learning:** `scikit-learn` (TF-IDF, Truncated SVD)
* **Vector Database:** `faiss-cpu`
* **LLM Provider:** `google-genai` (Gemini Flash)
* **Testing:** `pytest`

## Installation
1. Clone the repository.
2. Create a virtual environment: `python -m venv venv`
3. Activate the environment:
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`

## Configuration
Create a `.env` file in the root directory and add your Gemini API key:
```env
GEMINI_API_KEY=your_actual_api_key_here
```

## Usage

### Option 1: Streamlit Web UI (Recommended)
Launch the interactive web frontend:
```bash
streamlit run app/streamlit_app.py
```

**Web UI Features:**
* Interactive chat interface with sliding-window conversational memory and **+ New Chat** support
* **Minimizable Conversation History Window:** Dedicated right-hand History panel (just like Gemini / ChatGPT) that saves conversations persistently across sessions, supports searching, reopening, and deleting past chats, and can be minimized/restored with a single click
* **Document Upload & Live Re-indexing:** Upload `.txt`, `.md`, or `.pdf` files in the sidebar (combined with or replacing `sample_data`)
* **Live RAG Settings:** Adjust `Top-K`, `Memory window`, `Chunk size`, and `Chunk overlap` and rebuild the FAISS index live
* **Source & Chunk Inspector:** Expand any assistant reply to inspect the retrieved chunks, chunk indices, and FAISS L2 distances

### Option 2: Terminal CLI
Run the interactive terminal chatbot:
```bash
python -m app.chatbot
```

### Example Conversation
```
You: What is the refund policy?
Assistant: [Thinking...]
Assistant: Refunds are only allowed within 30 days of purchase. You must provide the original receipt.
  [Sources consulted: refund_policy.txt]

You: Are digital products included?
Assistant: [Thinking...]
Assistant: No, digital products cannot be refunded once downloaded.
  [Sources consulted: refund_policy.txt]
```

## Retrieval Evaluation
The retrieval pipeline is evaluated using a custom 12-question benchmark targeting a small corpus of sample documents (`evaluation/dataset.py`). To run the evaluation tests: `pytest test_rag.py -v`.
* **Top-1 Accuracy:** 100% (12/12)
* **Top-3 Accuracy:** 100% (12/12)

*Note: SVD compression is dynamically disabled for corpora with fewer than 10 documents to preserve orthogonal TF-IDF sparse math.*

## Limitations
* **Classical Vectorization:** TF-IDF relies on exact keyword overlap. If a user queries "puppy" but the document says "dog", the vectors will not match. Modern neural embeddings (like OpenAI text-embedding-3) are required for semantic meaning.
* **Basic Conversational Retrieval:** For follow-up questions, the system concatenates the previous query to the current one to give FAISS context. This works for simple chats but breaks down in complex, multi-turn tangents.

## Future Improvements
* Swap TF-IDF/SVD for a modern neural embedding model.
* Implement a Standalone Question Generator LLM step for robust conversational memory retrieval.
* Add support for additional file formats such as DOCX and HTML.
