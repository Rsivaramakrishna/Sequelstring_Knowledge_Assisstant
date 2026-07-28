# AI Research & Knowledge Assistant + Headless CMS Monorepo

## 📄 Project Overview
This repository contains a full-stack AI Research Assistant microservice built with **FastAPI**, **TensorFlow**, and **LangChain/ChromaDB** for Retrieval-Augmented Generation (RAG), integrated with a **Node.js Express** backend for Content Management System (CMS) block rendering.

---

## 🛠️ Architecture & Tech Stack

- **AI Microservice (`/ai-service`):**
  - **Framework:** Python 3.13, FastAPI, Uvicorn
  - **Machine Learning:** TensorFlow / Keras (`train_classifier.h5`) for multi-class document classification
  - **RAG & Search Engine:** LangChain, HuggingFace Sentence-Transformers (`all-MiniLM-L6-v2`), ChromaDB Vector Store, PyPDF
- **CMS Backend (`/backend`):**
  - **Framework:** Node.js, Express.js
- **Frontend Modules:**
  - `/admin-frontend`: React Admin Panel
  - `/public-frontend`: Public Layout Renderer

---

## 🚀 Quickstart Instructions

### 1. Run Python AI Service
```bash
cd ai-service
source venv/bin/activate
python main.py
