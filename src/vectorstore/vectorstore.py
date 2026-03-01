"""
Module for managing the vector storage and retrieval system.

This module provides the VectorStore class, which leverages FAISS for efficient 
similarity search and OpenAI embeddings to represent text in a high-dimensional space.
It manages the transition from processed document chunks to a searchable retriever index.
"""

from typing import List, Optional
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

load_dotenv()

class VectorStore:
    """
    A service class for managing FAISS vector indices and retrievers.

    This class handles the initialization of embeddings, the creation of a 
    vector store from document chunks, and the orchestration of similarity 
    searches. It acts as the "memory" component of the RAG pipeline.

    Attributes:
        embedding (OpenAIEmbeddings): The embedding model used for vectorization.
        vectorstore (Optional[FAISS]): The underlying FAISS index.
        retriever (Optional[VectorStoreRetriever]): The abstraction used for querying the index.
    """

    def __init__(self):
        """
        Initializes the VectorStore with OpenAI embedding models.
        """
        self.embedding = OpenAIEmbeddings()
        self.vectorstore = None
        self.retriever = None 

    def create_retriever(self, documents: List[Document], k: int = 4):
        """
        Creates a FAISS vector store from a list of documents and initializes a retriever.

        Args:
            documents (List[Document]): Processed document chunks to index.
            k (int): Number of documents to retrieve by default. Defaults to 4.
        """
        self.vectorstore = FAISS.from_documents(documents, self.embedding)
        self.retriever = self.vectorstore.as_retriever()
        return self.retriever

    def get_retriever(self):
        """
        Returns the existing retriever instance.

        Raises:
            ValueError: If the retriever has not been initialized via create_retriever.
        """
        if self.retriever is None:
            raise ValueError("Retriever not initialized. Please call 'create_retriever' with documents first.")
        return self.retriever
    
    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        """
        Performs a similarity search against the vector store for a given query.

        Args:
            query (str): The search query text.
            k (Optional[int]): If provided, overrides the default number of results to return.

        Raises:
            ValueError: If the vector store has not been initialized.

        Returns:
            List[Document]: A list of documents ranked by similarity to the query.
        """
        if self.retriever is None:
            raise ValueError("Retriever not initialized. Please call 'create_retriever' with documents first.")
        
            
        return self.retriever.invoke(query, k)