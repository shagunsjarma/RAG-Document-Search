import os 
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_groq import ChatGroq

load_dotenv()

class Config:
    
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    HF_TOKEN = os.getenv("HF_TOKEN")
    
    
    ##LLM MOdel 

    LLM_MODEL = ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=GROQ_API_KEY
    )
    
    URLS = [
        "https://en.wikipedia.org/wiki/Artificial_intelligence",
        "https://en.wikipedia.org/wiki/Language_model"
    ]
    @classmethod
    def init_llm(cls):
        """Initialize the llm model."""
        return cls.LLM_MODEL