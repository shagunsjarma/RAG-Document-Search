import streamlit as st
from pathlib import Path
import sys
import time

sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder

st.set_page_config(
    page_title = "RAG Search",
    page_icon = "🔍",
    layout = "centered"
)

st.markdown(
    """
    <style>
    stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True
)

def init_session_state():
    """Initialize session state variables."""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
    if 'history' not in st.session_state:
        st.session_state.history = []


@st.cache_resource 
def initialize_rag():
    """Initialize the RAG System."""
    try:
        llm = Config.init_llm()
        doc_processor = DocumentProcessor()
        vector_store = VectorStore()
        
        urls = Config.URLS
        documents = doc_processor.process_url(urls)
        
        vector_store.create_retriever(documents)
        
        graph_builder = GraphBuilder(
            retriever = vector_store.get_retriever(),
            llm = llm
        )
        
        graph_builder.build()
        return graph_builder, len(documents)
    except Exception as e:
        st.error(f"Error initializing RAG system: {e}")
        return None, 0

def main():
    """Main Application function."""
    init_session_state()
    
    st.title("🔍 RAG Search Application")
    st.markdown("Ask questions about the loaded documents.")
    
    if not st.session_state.initialized:
        with st.spinner("Initializing RAG System..."):
            st.session_state.rag_system, doc_count = initialize_rag()
            if st.session_state.rag_system:
                st.session_state.rag_system = st.session_state.rag_system
                st.session_state.initialized = True
                st.success(f"RAG System initialized with {doc_count} documents!")
    st.markdown("---")
    
    with st.form("search_form"):
        question = st.text_input("Enter your question:", placeholder="e.g., What are the key points about document X?")
        submit = st.form_submit_button("Search")
        
    if submit and question:
        if st.session_state.rag_system:
            with st.spinner("processing your question..."):
                start_time = time.time()
                #Get answer 
                response = st.session_state.rag_system.run(question)
                end_time = time.time()
                st.session_state.history.append({
                    "question": question,
                    "answer": response["answer"],
                    "retrieved_docs": response["retrieved_docs"],
                    "time_taken": end_time - start_time
                })
                st.markdown("### Answer:")
                st.success(response["answer"])
                with st.expander(" Source Documents"):
                    for i, doc in enumerate(response["retrieved_docs"], 1):
                        st.text_area(
                            f"Document {i+1}",
                            doc.page_content[:300] + "...",
                            height = 150,
                            disabled = True
                        )
                st.caption(f"Response generated in {end_time - start_time:.2f} seconds.")
    
    # Show History
    if st.session_state.history:
        st.markdown("---")
        st.markdown("### Search history")
        for entry in reversed(st.session_state.history[-3:]):
            st.markdown(f"**Question:** {entry['question']}")
            st.markdown(f"**Answer:** {entry['answer']}")
            st.caption(f"Time taken: {entry['time_taken']:.2f} seconds")
            st.markdown("---")
            
            
            
if __name__ == "__main__":
    main()
                
        