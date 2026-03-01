"""
Module containing the functional nodes for the RAG LangGraph.
"""

from src.state.state import RAGState 
from typing import List, Dict, Union
from langchain_core.documents import Document

class RAGNodes: 
    """
    Collection of granular processing steps (nodes) for the RAG pipeline.

    Each method in this class represents a state transition in the LangGraph,
    taking the current state as input and returning an updated state.
    """
    def __init__(self, retriever, llm): 
        """
        Initializes the processing nodes with necessary dependencies.

        Args:
            retriever: The retrieval component to fetch documents.
            llm: The language model for generation.
        """
        self.retriever = retriever 
        self.llm = llm 

    def retrieve_docs(self, state: RAGState)->RAGState:
        """
        Retrieves relevant documents from the vector store based on the user's question.

        Args:
            state (RAGState): The current graph state.

        Returns:
            RAGState: Updated state with retrieved documents added.
        """

        docs = self.retriever.invoke(state.question)
        # return the updated state. 
        return RAGState(
            question = state.question,
            retrieved_documents=docs)

    def generate_answer(self, state: RAGState)->RAGState:
        """
        Synthesizes an answer using the retrieved context and the user's question.

        Args:
            state (RAGState): The current graph state containing documents.

        Returns:
            RAGState: Updated state with the generated answer.
        """

        docs = state.retrieved_documents
        context = "\n\n".join([doc.page_content for doc in docs])
        question = state.question
        prompt = f"""
        Use the following context to answer the question. If the answer is not in the context, say so.

        Context: {context}
        Question: {question}
        Answer: 
        """
        answer = self.llm.invoke(prompt)
        return RAGState(
            question = state.question,
            retrieved_documents=docs,
            answer=answer.content)
        


        


        