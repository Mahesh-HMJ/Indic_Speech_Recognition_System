import whisper
import torch
import numpy as np
from typing import Dict, Optional, List, Tuple
import time
import logging

logger = logging.getLogger(__name__)

class WhisperInference:
    """Whisper ASR inference for Indic languages"""
    
    def __init__(self, model_name: str = "base"):
        """
        Initialize Whisper model
        
        Args:
            model_name: Model size (tiny, base, small, medium, large)
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading Whisper model: {model_name} on {self.device}")
        
        self.model = whisper.load_model(
            model_name,
            device=self.device
        )
        self.model_name = model_name
    
    def transcribe(self, audio_path: str,
                   language: Optional[str] = None,
                   beam_size: int = 5) -> Dict:
        """
        Transcribe audio with Whisper
        
        Args:
            audio_path: Path to audio file (MP3, WAV, etc.)
            language: Language code (e.g., 'hi' for Hindi, None for auto-detect)
            beam_size: Beam search width (higher = more accurate but slower)
        
        Returns:
            Dict with transcription, language, confidence, etc.
        """
        start_time = time.time()
        
        try:
            options = {
                'language': language,
                'beam_size': beam_size,
                'best_of': 5,
                'fp16': torch.cuda.is_available(),
            }
            
            result = self.model.transcribe(
                audio_path,
                **options
            )
            
            inference_time = time.time() - start_time
            
            return {
                'transcription': result['text'],
                'language': result.get('language', 'unknown'),
                'segments': [
                    {
                        'id': seg.get('id'),
                        'start': seg.get('start'),
                        'end': seg.get('end'),
                        'text': seg.get('text'),
                        'confidence': self._segment_confidence(seg),
                    }
                    for seg in result.get('segments', [])
                ],
                'confidence': self._calculate_confidence(result),
                'inference_time_ms': inference_time * 1000,
                'model': self.model_name,
                'device': self.device,
            }
        
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise
    
    def translate_to_english(self, audio_path: str) -> Dict:
        """
        Translate speech to English transcription
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Dict with English translation and source language
        """
        start_time = time.time()
        
        try:
            result = self.model.transcribe(
                audio_path,
                task='translate',
                beam_size=5,
                fp16=torch.cuda.is_available(),
            )
            
            inference_time = time.time() - start_time
            
            return {
                'source_language': result.get('language'),
                'english_translation': result['text'],
                'segments': result.get('segments', []),
                'inference_time_ms': inference_time * 1000,
                'model': self.model_name,
            }
        
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            raise
    
    def detect_language(self, audio_path: str) -> Dict:
        """
        Detect language from audio without transcription
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Dict with detected language and probabilities
        """
        try:
            audio = whisper.load_audio(audio_path)
            audio = whisper.pad_or_trim(audio)
            
            mel = whisper.log_mel_spectrogram(audio).to(self.device)
            
            _, probs = self.model.detect_language(mel)
            
            # Sort by probability
            sorted_langs = sorted(
                probs.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            return {
                'detected_language': max(probs, key=probs.get),
                'language_code': self._map_to_code(
                    max(probs, key=probs.get)
                ),
                'top_5_languages': sorted_langs[:5],
                'all_probabilities': probs,
            }
        
        except Exception as e:
            logger.error(f"Language detection failed: {e}")
            raise
    
    def batch_transcribe(self, audio_paths: List[str],
                        language: Optional[str] = None) -> List[Dict]:
        """
        Transcribe multiple audio files
        
        Args:
            audio_paths: List of audio file paths
            language: Language code (optional)
        
        Returns:
            List of transcription results
        """
        results = []
        for audio_path in audio_paths:
            try:
                result = self.transcribe(audio_path, language)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to transcribe {audio_path}: {e}")
                results.append({'error': str(e), 'path': audio_path})
        
        return results
    
    def _segment_confidence(self, segment: Dict) -> float:
        """Calculate confidence for individual segment"""
        if 'avg_logprob' in segment:
            return min(1.0, max(0.0, 1.0 + segment['avg_logprob']))
        return 0.0
    
    def _calculate_confidence(self, result: Dict) -> float:
        """Calculate overall confidence score from segments"""
        if not result.get('segments'):
            return 0.0
        
        confidences = [
            self._segment_confidence(seg)
            for seg in result['segments']
        ]
        
        if confidences:
            return np.mean(confidences)
        return 0.0
    
    def _map_to_code(self, language_name: str) -> str:
        """Map language name to ISO 639-1 code"""
        lang_map = {
            'hindi': 'hi',
            'tamil': 'ta',
            'telugu': 'te',
            'bengali': 'bn',
            'gujarati': 'gu',
            'kannada': 'kn',
            'malayalam': 'ml',
            'marathi': 'mr',
            'punjabi': 'pa',
            'urdu': 'ur',
            'english': 'en',
        }
        return lang_map.get(language_name.lower(), language_name)


# Language support reference
INDIC_LANGUAGES = {
    'hi': 'Hindi (हिन्दी)',
    'ta': 'Tamil (தமிழ்)',
    'te': 'Telugu (తెలుగు)',
    'bn': 'Bengali (বাংলা)',
    'gu': 'Gujarati (ગુજરાતી)',
    'kn': 'Kannada (ಕನ್ನಡ)',
    'ml': 'Malayalam (മലയാളം)',
    'mr': 'Marathi (मराठी)',
    'pa': 'Punjabi (ਪੰਜਾਬੀ)',
    'ur': 'Urdu (اردو)',
    'or': 'Odia (ଓଡ଼ିଆ)',
    'as': 'Assamese (অসমীয়া)',
}
