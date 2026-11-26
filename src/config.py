from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "MaintiDoc"
    ENVIRONMENT: str = "development"
    
    # Qdrant & Stockage
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    MINIO_ENDPOINT: str = "localhost:9000"
    
    # Modèles
    VLM_MODEL_ID: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    TEXT_EMBEDDING_MODEL: str = "BAAI/bge-m3"
    VISUAL_EMBEDDING_MODEL: str = "clip-ViT-B-32-multilingual-v1"
    
    # Sécurité
    JWT_SECRET_KEY: str = "super-secret-maintenance-key"
    JWT_ALGORITHM: str = "HS256"

    class Config:
        env_file = ".env"

settings = Settings()