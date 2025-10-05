# Pharmaceutical_Drug_Knowledge_Base_Multimodal_RAG

This project implements a **Retrieval-Augmented Generation (RAG)** system that integrates **text and image understanding** to provide intelligent diagnostic and pharmaceutical insights.  
It uses **CLIP** for multimodal (text + image) embeddings, **FAISS** for vector search, and **GPT-4.1** via LangChain + LangGraph for reasoning and explanation generation.

---

## Features

- **Multimodal Retrieval** → Handles both **PDF text** and **molecular images**.
- **CLIP-based Embeddings** → Unified semantic representation for text and images.
- **FAISS Vector Index** → Fast similarity search across large document stores.
- **LangGraph Workflow** → Structured, multi-stage reasoning pipeline.
- **LLM-Powered Explanations** → Uses GPT-4.1 for generating diagnostic summaries and drug insights.
- **Streamlit-Compatible** → Integrates seamlessly with an interactive web UI.

---

## Setup Instructions
```
1. Clone the Repository
git clone https://github.com/Viswa-Prakash/Pharmaceutical_Drug_Knowledge_Base_Multimodal_RAG.git

2. Create a Virtual Environment
python -m venv venv
venv\Scripts\activate    

3. Install Dependencies
pip install -r requirements.txt

4. Setup Environment Variables
OPENAI_API_KEY=your_openai_api_key_here

```

## How It Works
1. Ingestion

PDFs (manuals, research papers, clinical trials) are parsed using PyPDF2.

Text is split into chunks using RecursiveCharacterTextSplitter.

Each chunk is embedded using CLIP’s text encoder.

Molecular images are embedded using CLIP’s image encoder.

2. Storage

Both text and image embeddings are stored in a FAISS index.

Metadata (source, page, doc_type, etc.) is stored alongside each entry.

3. Query Processing

The user query is embedded with CLIP.

The FAISS store retrieves the most relevant text/image chunks.

A LangGraph pipeline processes the retrieved results in three stages:

Retrieve drug information.

Retrieve clinical trial data.

Generate final explanation via GPT-4.1.

4. Response Generation

GPT-4.1 synthesizes a response containing:

Drug information summaries.

Trial data insights.

Referenced molecular image names (if relevant).