import os
import uvicorn
from typing import List
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_openai import ChatOpenAI

from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder

# Load environment variables
load_dotenv()

# --- Models ---
class QuestionRequest(BaseModel):
    """Request model for RAG query."""
    question: str

class AnswerResponse(BaseModel):
    """Response model for RAG query."""
    question: str
    answer: str

# --- Global Components ---
# We keep these as globals so they persist across requests.
# In a production app, we'd use dependency injection or a service container.
rag_pipeline = {
    "builder": None
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan event manager to initialize the RAG pipeline on startup.
    This ensures that documents are indexed and the graph is built before 
    serving any requests.
    """
    print("\n[Senior AI Engineer] Initializing RAG Pipeline...")
    
    try:
        # 1. Ingestion
        processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
        
        # Path to your local data folder (relative to project root)
        sources = ["data"] 
        
        print(f"-> Indexing content from local source: {sources}")
        raw_docs = processor.load_documents(sources)
        chunked_docs = processor.split_documents(raw_docs)

        # --- ML LAYER ENRICHMENT ---
        from src.document_ingestion.ml_enricher import MLEnricher
        llm = ChatOpenAI(model="gpt-4o", temperature=0)
        enricher = MLEnricher(n_clusters=4) # Group into 4 semantic partitions
        
        # Perform K-Means and Metadata Labeling
        enriched_docs = enricher.enrich_documents(chunked_docs)
        enricher.summarize_clusters(enriched_docs, llm)
        print(f"-> ML Layer enriched {len(enriched_docs)} chunks with topic labels.")

        # 2. Vector Store (now with enriched metadata)
        vec_store = VectorStore()
        retriever = vec_store.create_retriever(enriched_docs, k=3)

        # 3. Graph Builder
        builder = GraphBuilder(retriever=retriever, llm=llm)
        builder.build()
        
        # Store in global dictionary
        rag_pipeline["builder"] = builder
        print("[Senior AI Engineer] RAG Pipeline Ready.\n")
    except Exception as e:
        print(f"[ERROR] Failed to initialize RAG Pipeline: {e}")
        # In a real app, you might want to exit if core components fail
        
    yield
    # Cleanup logic (if any) would go here

# --- FastAPI App ---
app = FastAPI(
    title="DocumentRAG API",
    description="A senior-grade RAG implementation using LangGraph and FastAPI.",
    version="1.0.0",
    lifespan=lifespan
)

@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """
    Exposes a single route to query the RAG pipeline.
    
    This endpoint takes a question, processes it through the ReAct agent graph,
    and returns the synthesized answer.
    """
    builder = rag_pipeline.get("builder")
    
    if not builder:
        raise HTTPException(
            status_code=503, 
            detail="RAG Pipeline not initialized or failed during startup."
        )

    try:
        # Run the graph
        result = builder.run(request.question)
        
        return AnswerResponse(
            question=request.question,
            answer=result['answer']
        )
    except Exception as e:
        print(f"[ERROR] during graph execution: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "ready": rag_pipeline["builder"] is not None}

if __name__ == "__main__":
    # Start the server
    uvicorn.run(app, host="0.0.0.0", port=8000)
