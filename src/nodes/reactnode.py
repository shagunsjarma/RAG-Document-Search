"""Langgraph nodes for RAG workflow + React  agent inside generate answer node."""

from typing import List, Optional
from src.state.ragstate import RAGState


from langchain_core.documents import Document
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage
from langchain.prebuilt import create_react_agent

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun

class RAGNodes:
    """Contains nodes for RAG workflow, including a React agent for answer generation."""
    
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self._agent = None
        
    def retrieve_docs(self, state: RAGState) -> RAGState:
        """Node to retrieve documents based on the question."""
        docs = self.retriever.invoke(state.question)
        return RAGState(
            question = state.question,
            retrieved_docs = docs
        )
    
    ##building a react agent with wikipedia tool as an example
    def _build_tools(self) -> List[Tool]:
        def retrieve_tool_fn(query: str) -> str:
            """Tool function to retrieve documents for the React agent."""
            docs: List[Document] = self.retriever.invoke(query)
            if not docs:
                return "No relevant documents found."
            merged = []
            for i, d in enumerate(docs[:8], start=1):
                meta = d.metadata if hasattr(d, "metadata") else {}
                title = meta.get("title") or meta.get("source") or f"Document {i}"
                merged.append(f"[{i}] {title}: {d.page_content}")
            return "\n\n".join(merged)
        retriever_tool = Tool(
            name="Document Retriever",
            description="Use this tool to retrieve relevant documents for a given query. Input is the question, output is a list of relevant documents.",
            func=retrieve_tool_fn
        )
        wikipedia_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=3, lang="en"))
        wikipedia_tool = Tool(
            name="Wikipedia Search",
            description="Use this tool to search Wikipedia for relevant information. Input is a query, output is a summary of relevant Wikipedia articles.",
            func=wikipedia_tool.run
        )
        tools = [retriever_tool, wikipedia_tool]
        return tools
    def _build_agent(self):
        """ReAct agent with tools."""
        tools = self._build_tools()
        system_prompt = (
            "You are a helpful RAG Assitant."
            "Prefer 'retriever' for user provided docs; use 'wikipedia' for general knowledge."
            "Return only the final useful answer."
        )
        self._agent = create_react_agent(
            llm = self.llm,
            tools = tools,
            system_prompt = system_prompt
        )
        
    def generate_answer(self, state: RAGState) -> RAGState:
        """Generate the answer using ReACT agent with retriver + Wikipedia."""
        if self._agent is None:
            self._builld_agent()
        response = self._agent.invoke({"message": HumanMessage(content=state.question)})
        messages = response.get("messages", [])
        answer: Optional[str] = None
        if messages:
            answer_msg = messages[-1]
            answer = getattr(answer_msg, "content", None)
        return RAGState(
            question = state.question,
            retrieved_docs = state.retrieved_docs,
            answer = answer or "No answer generated."
        )