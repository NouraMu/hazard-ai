# services/llm_service/config.py
import os
import sys
from dotenv import load_dotenv

load_dotenv()

# Add project root to path so we can import env.py
#sys.path.append("C:/Users/noura/SDS Bootcamp/hazard_capstone")

# Import environment variables from env.py
try:   
    SUPABASE_URL = os.getenv("SUPABASE_URL")
    SUPABASE_KEY = os.getenv("SUPABASE_KEY")
    DATABASE_URL = os.getenv("DATABASE_URL")
    OLLAMA_BASE = os.getenv("OLLAMA_BASE")
    EMBED_MODEL = os.getenv("EMBED_MODEL")
    OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL")
    
except ImportError:
    # Fallback to environment variables or defaults
    SUPABASE_URL = os.getenv("SUPABASE_URL", "your-supabase-url")
    SUPABASE_KEY = os.getenv("SUPABASE_KEY", "your-supabase-key")
    DATABASE_URL = os.DATABASE_URL("DATABASE_URL", "your-supabase-key")
    OLLAMA_BASE = os.getenv("OLLAMA_BASE", "http://127.0.0.1:11434")
    EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
    OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.1")