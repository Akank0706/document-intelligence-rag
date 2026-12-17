
from fastapi import FastAPI

app = FastAPI(
    title="Document Intelligence System",
    description="Backend API for the RAG-based document intelligence system",
    version="1.0.0"
)

@app.get("/")
def home():
    return {
        "message": "Document Intelligence System Backend is running!",
        "status": "success"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
