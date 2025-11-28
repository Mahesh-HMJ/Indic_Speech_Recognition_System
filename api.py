from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import tempfile
import os
import torch
import logging
import time
from datetime import datetime
import wandb
from dotenv import load_dotenv

from model_inference import WhisperInference, INDIC_LANGUAGES
from preprocessing import AudioPreprocessor

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Indic Speech Recognition API",
    description="Automatic Speech Recognition for 12+ Indian Languages using Whisper",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Initialize models (lazy loading for performance)
whisper_model = None
preprocessor = None

def get_whisper_model():
    """Lazy load Whisper model"""
    global whisper_model
    if whisper_model is None:
        model_name = os.getenv('WHISPER_MODEL', 'base')
        whisper_model = WhisperInference(model_name=model_name)
    return whisper_model

def get_preprocessor():
    """Lazy load audio preprocessor"""
    global preprocessor
    if preprocessor is None:
        preprocessor = AudioPreprocessor()
    return preprocessor

# Initialize W&B if API key is provided
if os.getenv('WANDB_API_KEY'):
    try:
        wandb.init(
            project="indic-asr-api",
            config={
                "model": os.getenv('WHISPER_MODEL', 'base'),
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "api_version": "1.0.0",
            },
            mode="online"
        )
    except Exception as e:
        logger.warning(f"W&B initialization failed: {e}")


# Pydantic models for responses
class TranscriptionSegment(BaseModel):
    id: Optional[int] = None
    start: float
    end: float
    text: str
    confidence: float


class TranscriptionResponse(BaseModel):
    transcription: str
    language: str
    segments: List[TranscriptionSegment]
    confidence: float
    inference_time_ms: float
    model: str
    device: str
    timestamp: str


class LanguageDetectionResponse(BaseModel):
    detected_language: str
    language_name: str
    top_5_languages: List[tuple]
    confidence: float


class TranslationResponse(BaseModel):
    source_language: str
    english_translation: str
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    cuda_available: bool
    timestamp: str


# API Endpoints

@app.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None)
):
    """
    Transcribe audio file to text
    
    Parameters:
    - file: Audio file (WAV, MP3, etc.)
    - language: Language code (optional, auto-detect if not provided)
    
    Returns:
    - Transcription with confidence scores and timing information
    """
    temp_path = None
    
    try:
        # Validate file
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(file.filename)[1] or '.wav'
        ) as tmp:
            contents = await file.read()
            tmp.write(contents)
            temp_path = tmp.name
        
        # Get models
        whisper = get_whisper_model()
        preproc = get_preprocessor()
        
        # Preprocess audio
        try:
            preprocessed = preproc.preprocess(temp_path)
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            raise HTTPException(status_code=400, detail=f"Audio processing error: {str(e)}")
        
        # Transcribe
        result = whisper.transcribe(
            temp_path,
            language=language
        )
        
        # Format response
        response = TranscriptionResponse(
            transcription=result['transcription'],
            language=result['language'],
            segments=[
                TranscriptionSegment(**seg)
                for seg in result['segments']
            ],
            confidence=result['confidence'],
            inference_time_ms=result['inference_time_ms'],
            model=result['model'],
            device=result['device'],
            timestamp=datetime.utcnow().isoformat()
        )
        
        # Log to W&B
        if os.getenv('WANDB_API_KEY'):
            try:
                wandb.log({
                    "inference_time_ms": result['inference_time_ms'],
                    "language": result['language'],
                    "confidence": result['confidence'],
                    "audio_duration": preprocessed['duration'],
                    "file_size_bytes": len(contents),
                })
            except Exception as e:
                logger.warning(f"W&B logging failed: {e}")
        
        return response
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception as e:
                logger.warning(f"Failed to delete temp file: {e}")


@app.post("/detect-language", response_model=LanguageDetectionResponse)
async def detect_language(file: UploadFile = File(...)):
    """
    Detect language from audio file
    
    Parameters:
    - file: Audio file
    
    Returns:
    - Detected language with confidence scores for top-5 candidates
    """
    temp_path = None
    
    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(file.filename)[1] or '.wav'
        ) as tmp:
            contents = await file.read()
            tmp.write(contents)
            temp_path = tmp.name
        
        whisper = get_whisper_model()
        result = whisper.detect_language(temp_path)
        
        detected_lang = result['detected_language']
        lang_name = INDIC_LANGUAGES.get(detected_lang, detected_lang)
        
        # Get confidence for top language
        top_confidence = max(result['all_probabilities'].values())
        
        response = LanguageDetectionResponse(
            detected_language=detected_lang,
            language_name=lang_name,
            top_5_languages=result['top_5_languages'][:5],
            confidence=float(top_confidence)
        )
        
        # Log to W&B
        if os.getenv('WANDB_API_KEY'):
            try:
                wandb.log({"detected_language": detected_lang})
            except Exception as e:
                logger.warning(f"W&B logging failed: {e}")
        
        return response
    
    except Exception as e:
        logger.error(f"Language detection error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except:
                pass


@app.post("/translate", response_model=TranslationResponse)
async def translate_audio(file: UploadFile = File(...)):
    """
    Translate speech to English
    
    Parameters:
    - file: Audio file in any supported language
    
    Returns:
    - English translation and source language
    """
    temp_path = None
    
    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(file.filename)[1] or '.wav'
        ) as tmp:
            contents = await file.read()
            tmp.write(contents)
            temp_path = tmp.name
        
        whisper = get_whisper_model()
        result = whisper.translate_to_english(temp_path)
        
        response = TranslationResponse(
            source_language=result['source_language'],
            english_translation=result['english_translation'],
            inference_time_ms=result['inference_time_ms']
        )
        
        # Log to W&B
        if os.getenv('WANDB_API_KEY'):
            try:
                wandb.log({
                    "translation_source": result['source_language'],
                    "translation_time_ms": result['inference_time_ms']
                })
            except Exception as e:
                logger.warning(f"W&B logging failed: {e}")
        
        return response
    
    except Exception as e:
        logger.error(f"Translation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except:
                pass


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model=os.getenv('WHISPER_MODEL', 'base'),
        device="cuda" if torch.cuda.is_available() else "cpu",
        cuda_available=torch.cuda.is_available(),
        timestamp=datetime.utcnow().isoformat()
    )


@app.get("/languages")
async def get_supported_languages():
    """Get list of supported Indic languages"""
    return {
        "supported_languages": INDIC_LANGUAGES,
        "count": len(INDIC_LANGUAGES)
    }


@app.get("/")
async def root():
    """API documentation endpoint"""
    return {
        "name": "Indic Speech Recognition API",
        "version": "1.0.0",
        "description": "Automatic Speech Recognition for Indian Languages",
        "endpoints": {
            "/transcribe": "POST - Transcribe audio file",
            "/detect-language": "POST - Detect language from audio",
            "/translate": "POST - Translate audio to English",
            "/languages": "GET - List supported languages",
            "/health": "GET - API health status",
            "/docs": "GET - Interactive API documentation",
        },
        "supported_languages": list(INDIC_LANGUAGES.keys())
    }


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "timestamp": datetime.utcnow().isoformat()},
    )


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv('PORT', 8000))
    host = os.getenv('HOST', '0.0.0.0')
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        workers=1
    )
