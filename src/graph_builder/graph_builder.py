"""Graph builder for LangGraph workflow."""

from langgraph.graph import StateGraph, END
from src.state.ragstate import RAGState
from src.nodes.nodes import RAGNodes


class GraphBuilder:
    """Builds and manages the state graph for RAG operations."""

    def __init__(self, retriever, llm):

        self.nodes = RAGNodes(retriever, llm)
        self.graph = None

    def build(self):

        builder = StateGraph(RAGState)

        # Add nodes
        builder.add_node("retrieve", self.nodes.retrieve_docs)
        builder.add_node("answer", self.nodes.generate_answer)

        # Graph flow
        builder.set_entry_point("retrieve")

        builder.add_edge("retrieve", "answer")
        builder.add_edge("answer", END)

        self.graph = builder.compile()

        return self.graph

    def run(self, question: str) -> RAGState:

        if self.graph is None:
            self.build()

        initial_state = RAGState(
            question=question,
            retrieved_docs=[]
        )

        return self.graph.invoke(initial_state)
