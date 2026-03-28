"""Configuration settings for the LLM Fine-tuning Platform."""

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable overrides."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=True, extra="ignore"
    )

    # Project Metadata
    PROJECT_NAME: str = "Domain-Specific LLM Fine-Tuning Platform"
    VERSION: str = "0.1.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    MODELS_DIR: Path = DATA_DIR / "models"
    LOGS_DIR: Path = BASE_DIR / "logs"
    CACHE_DIR: Path = BASE_DIR / ".cache"

    # API Keys and Credentials
    OPENAI_API_KEY: Optional[str] = None
    HUGGINGFACE_TOKEN: Optional[str] = None
    KAGGLE_USERNAME: Optional[str] = None
    KAGGLE_KEY: Optional[str] = None

    # Model Configuration
    BASE_MODEL: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    MODEL_NAME: str = "llama-3-8b-instruct-finetuned"
    MAX_SEQ_LENGTH: int = 4096
    BATCH_SIZE: int = 4
    GRADIENT_ACCUMULATION_STEPS: int = 16
    LEARNING_RATE: float = 2e-4
    NUM_EPOCHS: int = 3
    WARMUP_STEPS: int = 100

    # PEFT Configuration (LoRA/QLoRA)
    USE_PEFT: bool = True
    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05
    LORA_TARGET_MODULES: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]
    USE_QLORA: bool = True
    BNB_4BIT: bool = True

    # Training Configuration
    MIXED_PRECISION: str = "bf16"
    GRADIENT_CHECKPOINTING: bool = True
    USE_FLASH_ATTENTION: bool = False
    NUM_GPUS: int = 1

    # DPO Configuration
    DPO_BETA: float = 0.1
    DPO_MAX_PROMPT_LENGTH: int = 512
    DPO_MAX_LENGTH: int = 1024

    # RAG Configuration
    EMBEDDING_MODEL: str = "BAAI/bge-large-en-v1.5"
    VECTOR_DIM: int = 1024
    RETRIEVAL_TOP_K: int = 5
    RERANK_TOP_K: int = 3
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    USE_HYBRID_SEARCH: bool = True

    # Database Configuration
    DATABASE_URL: str = "postgresql://user:password@localhost:5432/llm_platform"
    REDIS_URL: str = "redis://localhost:6379/0"

    # Elasticsearch Configuration
    ELASTICSEARCH_URL: str = "http://localhost:9200"
    ELASTICSEARCH_INDEX: str = "documents"

    # MLflow Configuration
    MLFLOW_TRACKING_URI: str = "file:./mlruns"
    MLFLOW_EXPERIMENT_NAME: str = "llm_fine_tuning"

    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 4
    API_RELOAD: bool = False
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:8000"]

    # Success Metrics (from PRD)
    TARGET_ACCURACY: float = 0.90
    TARGET_F1_SCORE: float = 0.85
    TARGET_PRECISION: float = 0.88
    TARGET_RECALL: float = 0.87
    TARGET_HALLUCINATION_RATE: float = 0.01
    TARGET_WIN_RATE: float = 0.65
    TARGET_P95_LATENCY_MS: int = 500

    # Security
    SECRET_KEY: str = "change-this-secret-key-in-production"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    ALGORITHM: str = "HS256"

    # Rate Limiting
    RATE_LIMIT_PER_MINUTE: int = 60
    RATE_LIMIT_BURST: int = 100

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ensure_directories()

    def _ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        for dir_path in [
            self.DATA_DIR,
            self.RAW_DATA_DIR,
            self.PROCESSED_DATA_DIR,
            self.MODELS_DIR,
            self.LOGS_DIR,
            self.CACHE_DIR,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
