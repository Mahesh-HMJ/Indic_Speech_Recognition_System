"""
Quick test script to verify your installation
Run: python test_inference.py
"""

import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Test all critical imports"""
    logger.info("Testing imports...")
    
    try:
        import torch
        logger.info(f"✓ PyTorch {torch.__version__}")
    except ImportError as e:
        logger.error(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import transformers
        logger.info(f"✓ Transformers {transformers.__version__}")
    except ImportError as e:
        logger.error(f"✗ Transformers import failed: {e}")
        return False
    
    try:
        import whisper
        logger.info(f"✓ Whisper imported")
    except ImportError as e:
        logger.error(f"✗ Whisper import failed: {e}")
        return False
    
    try:
        import fastapi
        logger.info(f"✓ FastAPI {fastapi.__version__}")
    except ImportError as e:
        logger.error(f"✗ FastAPI import failed: {e}")
        return False
    
    try:
        import pandas
        logger.info(f"✓ Pandas {pandas.__version__}")
    except ImportError as e:
        logger.error(f"✗ Pandas import failed: {e}")
        return False
    
    try:
        import librosa
        logger.info(f"✓ librosa {librosa.__version__}")
    except ImportError as e:
        logger.error(f"✗ librosa import failed: {e}")
        return False
    
    try:
        import pyspark
        logger.info(f"✓ PySpark {pyspark.__version__}")
    except ImportError as e:
        logger.error(f"✗ PySpark import failed: {e}")
        return False
    
    return True

def test_local_modules():
    """Test project modules"""
    logger.info("\nTesting project modules...")
    
    try:
        from preprocessing import AudioPreprocessor
        logger.info("✓ AudioPreprocessor imported")
    except ImportError as e:
        logger.error(f"✗ AudioPreprocessor import failed: {e}")
        return False
    
    try:
        from data_pipeline import DataPipeline
        logger.info("✓ DataPipeline imported")
    except ImportError as e:
        logger.error(f"✗ DataPipeline import failed: {e}")
        return False
    
    try:
        from model_inference import WhisperInference
        logger.info("✓ WhisperInference imported")
    except ImportError as e:
        logger.error(f"✗ WhisperInference import failed: {e}")
        return False
    
    return True

def test_device():
    """Test GPU/CPU availability"""
    logger.info("\nTesting device availability...")
    
    import torch
    
    cuda_available = torch.cuda.is_available()
    device = "CUDA (GPU)" if cuda_available else "CPU"
    
    logger.info(f"✓ Device: {device}")
    if cuda_available:
        logger.info(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    return True

def main():
    """Run all tests"""
    logger.info("=" * 50)
    logger.info("Indic ASR - Installation Test")
    logger.info("=" * 50)
    
    # Test imports
    if not test_imports():
        logger.error("\n❌ Import tests failed!")
        return False
    
    # Test modules
    if not test_local_modules():
        logger.error("\n❌ Module tests failed!")
        return False
    
    # Test device
    if not test_device():
        logger.error("\n❌ Device tests failed!")
        return False
    
    logger.info("\n" + "=" * 50)
    logger.info("✅ All tests passed! Ready to use.")
    logger.info("=" * 50)
    logger.info("\nNext steps:")
    logger.info("1. Copy .env.example to .env and configure")
    logger.info("2. Start API: uvicorn api:app --reload")
    logger.info("3. Visit: http://localhost:8000/docs")
    logger.info("\nOr use Docker:")
    logger.info("docker-compose up -d")
    
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
