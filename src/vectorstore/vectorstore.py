from typing import List
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

class VectorStore:
    """Handle vector store operations for document retrieval."""
    
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.embedding_model = embedding_model
        self.embeddings = HuggingFaceEmbeddings(model_name = self.embedding_model)
        self.vector_store = None
        self.retriever = None
        

    
    def create_retriever(self, documents: List[Document]):
        """ Create a FAISS vector store and retriever from the provided documents."""
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        self.retriever = self.vector_store.as_retriever()
        
    def get_retriever(self):
        """Get the retriever for querying the vector store."""
        if self.retriever is None:
            raise ValueError("Retriever not created. Call create_retriever first.")
        return self.retriever
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        """Retrieve relevant documents based on the query."""
        if self.retriever is None:
            raise ValueError("Retriever not created. Call create_retriever first.")
        return self.retriever.invoke(query)