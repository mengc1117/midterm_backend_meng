import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "UniSupport CBT System"
    HOST_URL: str = os.getenv("HOST_URL", "http://localhost:8000")
    
    API_KEY: str = os.getenv("API_KEY", "")
    BASE_URL: str = "https://api.deepseek.com"

    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL: str = "deepseek-chat"
    
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    DATA_PATH: str = os.path.join(BASE_DIR, "data")     
    STATIC_DIR: str = os.path.join(BASE_DIR, "static")    
    DB_PATH: str = os.path.join(BASE_DIR, "vector_db")   

    class Config:
        env_file = ".env"

settings = Settings()
