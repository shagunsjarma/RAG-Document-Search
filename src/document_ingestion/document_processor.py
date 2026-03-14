from typing import List 
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


from typing import List, Union
from pathlib import Path
from langchain_community.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    TextLoader,
    PyPDFDirectoryLoader
)

class DocumentProcessor:
    """Handle documnent loading and processing for ingestion."""
    
    def __init__(self, chunk_size: int= 500, chunk_overlap: int= 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
    
    def load_from_url(self, url: str) -> List[Document]:
        """Load document from a URL."""
        loader = WebBaseLoader(url)
        return loader.load()
    
    def load_from_pdf_dir(self, dir_path: Union[str, Path]) -> List[Document]:
        """Load documents from a directory of PDFs."""
        loader = PyPDFDirectoryLoader(str(dir_path))
        return loader.load()
    
    def load_from_txt(self, file_path: Union[str, Path]) -> List[Document]:
        """Load document from a text file."""
        loader = TextLoader(str(file_path), encoding='utf-8')
        return loader.load()
    
    def load_from_pdf(self, file_path: Union[str, Path]) -> List[Document]:
        """Load document from a PDF file."""
        loader = PyPDFLoader(str(file_path))
        return loader.load()

    def load_documents(self, sources: List[str]) -> List[Document]:
        docs: List[Document] = []
        for source in sources:
            if source.startswith("http://") or source.startswith("https://"):
                docs.extend(self.load_from_url(source))
            elif source.endswith(".pdf"):
                docs.extend(self.load_from_pdf(source))
            elif source.endswith(".txt"):
                docs.extend(self.load_from_txt(source))
            elif Path(source).is_dir():
                docs.extend(self.load_from_pdf_dir(source))
            else:
                #print(f"Unsupported source format: {source}")
                raise ValueError(f"Unsupported source format: {source}")
        return docs
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into smaller chunks."""
        #return self.splitter.create_documents([doc.page_content for doc in documents])
        return self.splitter.split_documents(documents)
    
    def process_url(self, urls: List[str]) -> List[Document]:
        """Process documents from URLs."""
        docs = self.load_documents(urls)
        return self.split_documents(docs)
    
    