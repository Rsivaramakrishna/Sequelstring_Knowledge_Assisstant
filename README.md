# Sequelstring_Knowledge_Assisstant
The goal of this project is to build a production-grade, enterprise-ready AI Research &amp; Knowledge Assistant designed to process, analyze, and query large repositories of unstructured PDF documents (such as technical specifications, whitepapers, and academic publications).

# AI Research & Knowledge Assistant + Headless CMS Monorepo

## 📄 Project Overview
[cite_start]This repository contains a full-stack AI Research Assistant microservice built with **FastAPI**, **TensorFlow**, and **LangChain/ChromaDB** for Retrieval-Augmented Generation (RAG) [cite: 6, 20, 78, 105][cite_start], integrated with a **Node.js Express** backend for Content Management System (CMS) block rendering[cite: 206].

---

## 🛠️ Architecture & Tech Stack

- **AI Microservice (`/ai-service`):**
  - [cite_start]**Framework:** Python 3.13, FastAPI, Uvicorn [cite: 128, 174]
  - [cite_start]**Machine Learning:** TensorFlow / Keras (`train_classifier.h5`) for multi-class document classification [cite: 105, 133, 175]
  - [cite_start]**RAG & Search Engine:** LangChain, HuggingFace Sentence-Transformers (`all-MiniLM-L6-v2`), ChromaDB Vector Store, PyPDF [cite: 63, 66, 67, 136]
- **CMS Backend (`/backend`):**
  - [cite_start]**Framework:** Node.js, Express.js [cite: 206]
- **Frontend App Modules:**
  - [cite_start]`/admin-frontend`: React Admin Panel [cite: 124]
  - [cite_start]`/public-frontend`: Public Layout Renderer [cite: 126]

---

## 📡 API Endpoints

| Service | Method | Endpoint | Description |
| :--- | :--- | :--- | :--- |
| **AI Service** | `POST` | `/api/v1/classify-text` | Classifies raw text into domain categories using TensorFlow. |
| **AI Service** | `POST` | `/api/v1/documents/upload` | Ingests PDF, chunks text, creates embeddings, indexes into ChromaDB, & predicts category. |
| **AI Service** | `POST` | `/api/v1/rag/ask` | Queries vector DB and returns semantic context snippets with source citations. |
| **CMS Backend**| `GET`  | `/api/v1/content/pages/:slug` | Retrieves dynamic block schema for frontend rendering. |
