from pydantic_settings import BaseSettings
from typing import Optional
import os
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    # App Configuration
    app_name: str = "RAG Evaluator API"
    version: str = "1.0.0"
    debug: bool = False
    
    # Database Configuration
    mongo_uri: str = os.getenv("MONGO_URI")
    database_name: str = os.getenv("DATABASE_NAME")
    
    # JWT Configuration
    jwt_secret: str = os.getenv("JWT_SECRET")
    jwt_algorithm: str = os.getenv("JWT_ALGORITHM", "HS256")
    access_token_expire_minutes: int = 30
    reset_token_expire_minutes: int = 10
    
    # Email Configuration
    sendgrid_api_key: Optional[str] = os.getenv("SENDGRID_API_KEY")
    sendgrid_from_email: str = os.getenv("SENDGRID_FROM_EMAIL")
    
    # AI Configuration
    gemini_api_key: Optional[str] = os.getenv("GEMINI_API_KEY")
    gemini_model_name: str = os.getenv("GEMINI_MODEL_NAME")
    
    # Groq Configuration (secondary LLM judge)
    groq_api_key: Optional[str] = os.getenv("GROQ_API_KEY")
    groq_model_name: str = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
    
    # OpenAI Configuration (optional — for future ChatGPT support)
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    openai_model_name: str = os.getenv("OPENAI_MODEL_NAME")
    
    # CORS Configuration
    cors_origins: list = ["*"] 
    cors_credentials: bool = True
    cors_methods: list = ["*"]
    cors_headers: list = ["*"]
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Create global settings instance
settings = Settings()