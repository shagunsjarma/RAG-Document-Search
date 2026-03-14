from src.state.ragstate import RAGState

class RAGNodes:

    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm

    def retrieve_docs(self, state: RAGState) -> RAGState:
        """Retrieve documents based on question"""

        docs = self.retriever.invoke(state.question)

        return RAGState(
            question=state.question,
            retrieved_docs=docs
        )

    def generate_answer(self, state: RAGState) -> RAGState:
        """Generate answer using retrieved documents"""

        context = "\n\n".join(
            [doc.page_content for doc in state.retrieved_docs]
        )

        prompt = f"""
Answer the question based on the context.

Context:
{context}

Question:
{state.question}
"""

        response = self.llm.invoke(prompt)

        return RAGState(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=response.content
        )
