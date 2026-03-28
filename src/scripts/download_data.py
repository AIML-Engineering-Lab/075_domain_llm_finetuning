"""Download data from various sources."""

import sys
import logging
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import settings, setup_logging, get_logger
from src.data import DataLoader

setup_logging()
logger = get_logger(__name__)


def download_kaggle_dataset(dataset_name: str, output_dir: Path) -> None:
    """Download dataset from Kaggle."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        
        logger.info(f"Downloading Kaggle dataset: {dataset_name}")
        api = KaggleApi()
        api.authenticate()
        
        api.dataset_download_files(
            dataset_name,
            path=str(output_dir),
            unzip=True
        )
        logger.info(f"Dataset downloaded to {output_dir}")
    except Exception as e:
        logger.error(f"Failed to download Kaggle dataset: {e}")
        raise


def download_huggingface_dataset(dataset_name: str, output_dir: Path) -> None:
    """Download dataset from HuggingFace."""
    try:
        from huggingface_hub import snapshot_download
        
        logger.info(f"Downloading HuggingFace dataset: {dataset_name}")
        snapshot_download(
            repo_id=dataset_name,
            repo_type="dataset",
            local_dir=str(output_dir),
            token=settings.HUGGINGFACE_TOKEN,
        )
        logger.info(f"Dataset downloaded to {output_dir}")
    except Exception as e:
        logger.error(f"Failed to download HuggingFace dataset: {e}")
        raise


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Download datasets")
    parser.add_argument("--source", choices=["kaggle", "huggingface"], required=True)
    parser.add_argument("--dataset", required=True, help="Dataset name/ID")
    parser.add_argument("--output", default=str(settings.RAW_DATA_DIR), help="Output directory")
    
    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.source == "kaggle":
        download_kaggle_dataset(args.dataset, output_dir)
    elif args.source == "huggingface":
        download_huggingface_dataset(args.dataset, output_dir)
    
    logger.info("Download complete!")


if __name__ == "__main__":
    main()
