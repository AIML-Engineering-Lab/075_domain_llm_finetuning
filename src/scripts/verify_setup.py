"""Verify setup and dependencies."""

import sys
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_imports():
    """Check if all required packages are installed."""
    required_packages = [
        "torch",
        "transformers",
        "peft",
        "datasets",
        "fastapi",
        "sentence_transformers",
        "mlflow",
    ]
    
    # FAISS can hang on macOS, so we skip it for now
    # It will be checked when actually used in RAG modules
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            logger.info(f"✓ {package} installed")
        except ImportError:
            missing.append(package)
            logger.error(f"✗ {package} NOT installed")
    
    # Try FAISS separately with warning if it fails
    try:
        import faiss
        logger.info(f"✓ faiss installed")
    except Exception as e:
        logger.warning(f"⚠ faiss import issue (may work in actual usage): {e}")
    
    return missing


def check_env_vars():
    """Check environment variables."""
    from src.config import settings
    
    logger.info("\nChecking environment variables...")
    
    if not settings.HUGGINGFACE_TOKEN:
        logger.warning("HUGGINGFACE_TOKEN not set")
    else:
        logger.info("✓ HUGGINGFACE_TOKEN set")
    
    if not settings.KAGGLE_USERNAME or not settings.KAGGLE_KEY:
        logger.warning("Kaggle credentials not set")
    else:
        logger.info("✓ Kaggle credentials set")


def check_directories():
    """Check if directories exist."""
    from src.config import settings
    
    logger.info("\nChecking directories...")
    
    dirs = [
        settings.DATA_DIR,
        settings.RAW_DATA_DIR,
        settings.PROCESSED_DATA_DIR,
        settings.MODELS_DIR,
        settings.LOGS_DIR,
    ]
    
    for dir_path in dirs:
        if dir_path.exists():
            logger.info(f"✓ {dir_path} exists")
        else:
            logger.error(f"✗ {dir_path} does NOT exist")


def main():
    """Run all checks."""
    logger.info("=== Setup Verification ===\n")
    
    logger.info("Checking Python version...")
    logger.info(f"Python {sys.version}")
    
    logger.info("\nChecking package installations...")
    missing = check_imports()
    
    check_env_vars()
    check_directories()
    
    if missing:
        logger.error(f"\n✗ Missing packages: {', '.join(missing)}")
        logger.error("Run: poetry install")
        sys.exit(1)
    else:
        logger.info("\n✓ All checks passed!")


if __name__ == "__main__":
    main()
