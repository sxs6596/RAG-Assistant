"""
Module for constructing and orchestrating the RAG control flow graph.
"""

from langgraph.graph import StateGraph, MessagesState, add_messages, START, END
from src.state.state import RAGState 
from src.nodes.reactnode import ReactNode

class GraphBuilder: 
    """
    Orchestrator for building and executing the LangGraph-based RAG pipeline.

    This class assembles the various logical nodes (retrieval, generation, etc.) 
    into a directed acyclic graph (DAG) and compiles it into an executable 
    workflow.
    """
    def __init__(self, retriever, llm):
        """
        Initializes the GraphBuilder with core LLM and Retrieval components.

        Args:
            retriever: The retrieval component used to fetch context.
            llm: The language model used for answering questions.
        """
        self.nodes = ReactNode(retriever, llm)
        self.graph = None 

    def build(self): 
        """
        Defines the graph topology, adds nodes/edges, and compiles the workflow.

        Returns:
            CompiledGraph: The ready-to-use LangGraph workflow.
        """
        graph_builder = StateGraph(RAGState)
        
        # add the nodes to the graph. 
        graph_builder.add_node("retriever", self.nodes.retrieve_docs)
        graph_builder.add_node("responder", self.nodes.generate_answer) 

        # now add the edges 
        graph_builder.set_entry_point("retriever")
        graph_builder.add_edge("retriever", "responder")
        graph_builder.add_edge("responder", END)
        
        self.graph = graph_builder.compile()
        return self.graph 

    def run(self, question:str): 
        """
        Executes the compiled RAG graph for a given user question.

        Args:
            question (str): The user query to process.

        Returns:
            dict: The final state of the graph execution containing the answer.
        """

        initial_state = RAGState(question=question)
        return self.graph.invoke(initial_state)
        
        