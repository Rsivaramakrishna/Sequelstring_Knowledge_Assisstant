from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
import tensorflow as tf
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import shutil
import os

app = FastAPI(
    title="AI Research Assistant Service",
    description="APIs for Document Classification (TensorFlow) and Semantic RAG Search"
)

class TextRequest(BaseModel):
    text: str

class QueryRequest(BaseModel):
    query: str

MODEL_PATH = "train_classifier.h5"
try:
    classifier_model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ TensorFlow Model Loaded Successfully!")
except Exception as e:
    classifier_model = None

CATEGORIES = ["Artificial Intelligence", "Machine Learning", "Computer Vision", "Cyber Security"]

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = Chroma(embedding_function=embeddings, persist_directory="./chroma_db")

@app.get("/")
def home():
    return {"status": "Online", "service": "AI Research Assistant Microservice"}

@app.post("/api/v1/classify-text")
def classify_text(payload: TextRequest):
    if not classifier_model:
        raise HTTPException(status_code=500, detail="TensorFlow model is not loaded.")
    input_tensor = tf.constant([payload.text])
    predictions = classifier_model.predict(input_tensor, verbose=0)
    predicted_index = int(predictions.argmax())
    return {
        "text_snippet": payload.text,
        "predicted_category": CATEGORIES[predicted_index],
        "confidence_score": round(float(predictions[0][predicted_index]), 4)
    }

@app.post("/api/v1/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    os.makedirs("./uploads", exist_ok=True)
    file_path = f"./uploads/{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(docs)
        vector_db.add_documents(chunks)

        sample_text = docs[0].page_content if docs else ""
        pred_cat = "Unknown"
        if classifier_model and sample_text:
            pred = classifier_model.predict(tf.constant([sample_text[:200]]), verbose=0)
            pred_cat = CATEGORIES[int(pred.argmax())]

        return {
            "filename": file.filename,
            "total_pages": len(docs),
            "total_chunks": len(chunks),
            "predicted_category": pred_cat,
            "status": "PROCESSED AND INDEXED"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF Processing Error: {str(e)}")

@app.post("/api/v1/rag/ask")
def ask_question(payload: QueryRequest):
    results = vector_db.similarity_search_with_score(payload.query, k=3)
    retrieved_context = []
    sources = []

    for doc, score in results:
        retrieved_context.append(doc.page_content)
        sources.append({
            "document": os.path.basename(doc.metadata.get("source", "PDF Document")),
            "page": doc.metadata.get("page", 0) + 1
        })

    return {
        "query": payload.query,
        "retrieved_context": retrieved_context,
        "sources": sources,
        "answer": f"Based on retrieved sources: {' '.join(retrieved_context[:2])}"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
