"""
Module for ReAct-based agentic nodes using the LangChain-Classic framework.
"""

from typing import List, Optional
from langchain_classic.agents import initialize_agent, AgentType, AgentExecutor
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from src.state.state import RAGState
from langchain_core.documents import Document

class ReactNode: 
    """
    A processing node that uses a ReAct agent (via LangChain-Classic) to 
    dynamically decide which tools to use for answering a user question.
    """
    def __init__(self, retriever, llm): 
        self.llm = llm 
        self.retriever = retriever 
        self._agent_executor: Optional[AgentExecutor] = None 

    def retrieve_docs(self, state: RAGState) -> RAGState: 
        """
        Manually trigger retrieval for the current question in the state.
        Args:
            state (RAGState): The current graph state.
        Returns:
            RAGState: Updated state with retrieved documents.
        """
        if self.retriever is None: 
            raise ValueError("Retriever not initialized.")

        docs = self.retriever.invoke(state.question)

        return RAGState(
            question=state.question,
            retrieved_documents=docs,
            answer=state.answer
        )

    def build_tools(self) -> List[Tool]: 
        """
        Initializes the suite of tools available to the ReAct agent.
        """
        tools = [] 
        
        # 1. Wikipedia Tool
        wiki_wrapper = WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=500)
        wiki_tool = WikipediaQueryRun(api_wrapper=wiki_wrapper)
        
        # 2. Arxiv Tool
        arxiv_wrapper = ArxivAPIWrapper(top_k_results=3, doc_content_chars_max=500)
        arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)
        
        tools.append(Tool(
            name="Wikipedia",
            func=wiki_tool.invoke,
            description="Good for answering general knowledge or current events questions."
        ))
        
        tools.append(Tool(
            name="Arxiv",
            func=arxiv_tool.invoke,
            description="Good for scientific, technical, or research-related questions."
        ))
        
        # 3. Local Document Retriever Tool
        tools.append(Tool(
            name="Internal_Knowledge_Base",
            func=self.retriever.invoke,
            description="MANDATORY: Always check this tool first for any specific names, people, projects, or local context. This contains the primary source of truth."
        ))
        
        return tools 

    def build_agent(self) -> AgentExecutor:
        """
        Constructs a robust AgentExecutor using the LangChain-Classic framework.
        Includes a specialized system prefix to prevent iteration loops on greetings.
        """
        tools = self.build_tools() 
        
        # We add a prefix to the prompt to guide the agent's behavior for local data
        prefix = """You are a helpful AI Assistant with access to tools. 
        MANDATORY PRIORITY: When asked about people, names, or local project details, 
        you MUST use the 'Internal_Knowledge_Base' tool BEFORE checking any other source.
        Only use Wikipedia or Arxiv if the internal knowledge base gives no results.
        If the user greets you or asks a simple question that doesn't require tools, 
        provide a 'Final Answer' immediately."""

        self._agent_executor = initialize_agent(
            tools=tools,
            llm=self.llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=5, # Safety cap to prevent infinite billing/loops
            agent_kwargs={
                'prefix': prefix
            }
        )
        return self._agent_executor 

    def generate_answer(self, state: RAGState) -> RAGState: 
        """
        Synthesizes an answer using the ReAct agent executor.
        Args:
            state (RAGState): The current graph state.
        Returns:
            RAGState: Updated state with the agent's response.
        """
        if self._agent_executor is None: 
            self.build_agent()
        
        # Standard AgentExecutor invocation
        response = self._agent_executor.invoke({"input": state.question})
        
        # Extract the final output string
        answer = response.get("output", "Search failed to produce a coherent answer.")

        return RAGState(
            question=state.question, 
            retrieved_documents=state.retrieved_documents, 
            answer=answer
        )
