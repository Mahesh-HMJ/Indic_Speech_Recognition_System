import librosa
import numpy as np
from scipy import signal
import torch
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)

class AudioPreprocessor:
    """Audio preprocessing with librosa - handles Indic language audio"""
    
    def __init__(self, sr: int = 16000):
        self.sr = sr
        self.target_length = sr * 30  # 30 second max
    
    def load_audio(self, audio_path: str) -> np.ndarray:
        """Load & resample audio to 16kHz"""
        try:
            waveform, sr = librosa.load(
                audio_path, 
                sr=self.sr,
                mono=True
            )
            logger.info(f"Loaded audio: {audio_path}, shape: {waveform.shape}")
            return waveform
        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            raise
    
    def normalize_audio(self, waveform: np.ndarray) -> np.ndarray:
        """Normalize to [-1, 1] range"""
        max_val = np.abs(waveform).max()
        if max_val > 0:
            waveform = waveform / max_val
        return waveform
    
    def extract_mfcc(self, waveform: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """Extract MFCC (Mel-Frequency Cepstral Coefficients) features"""
        mfcc = librosa.feature.mfcc(
            y=waveform,
            sr=self.sr,
            n_mfcc=n_mfcc,
            n_fft=2048,
            hop_length=512
        )
        return mfcc
    
    def extract_melspec(self, waveform: np.ndarray) -> np.ndarray:
        """Extract mel-spectrogram"""
        melspec = librosa.feature.melspectrogram(
            y=waveform,
            sr=self.sr,
            n_mels=80,
            n_fft=2048,
            hop_length=512
        )
        melspec_db = librosa.power_to_db(
            melspec, ref=np.max
        )
        return melspec_db
    
    def extract_zero_crossing_rate(self, waveform: np.ndarray) -> np.ndarray:
        """Extract zero crossing rate (useful for phoneme detection)"""
        zcr = librosa.feature.zero_crossing_rate(waveform)[0]
        return zcr
    
    def extract_spectral_centroid(self, waveform: np.ndarray) -> np.ndarray:
        """Extract spectral centroid"""
        centroid = librosa.feature.spectral_centroid(
            y=waveform,
            sr=self.sr
        )[0]
        return centroid
    
    def trim_silence(self, waveform: np.ndarray, 
                     top_db: int = 25) -> np.ndarray:
        """Trim silence from beginning and end"""
        trimmed, _ = librosa.effects.trim(
            waveform,
            top_db=top_db
        )
        return trimmed
    
    def preprocess(self, audio_path: str) -> Dict:
        """Complete preprocessing pipeline"""
        # Load
        waveform = self.load_audio(audio_path)
        
        # Normalize
        waveform = self.normalize_audio(waveform)
        
        # Trim silence
        waveform = self.trim_silence(waveform)
        
        # Pad or truncate to target length
        if len(waveform) < self.target_length:
            waveform = np.pad(
                waveform,
                (0, self.target_length - len(waveform))
            )
        else:
            waveform = waveform[:self.target_length]
        
        # Extract features
        mfcc = self.extract_mfcc(waveform)
        melspec = self.extract_melspec(waveform)
        zcr = self.extract_zero_crossing_rate(waveform)
        spectral_centroid = self.extract_spectral_centroid(waveform)
        
        return {
            'waveform': waveform,
            'mfcc': mfcc,
            'melspec': melspec,
            'zcr': zcr,
            'spectral_centroid': spectral_centroid,
            'duration': len(waveform) / self.sr,
            'sample_rate': self.sr,
            'n_samples': len(waveform)
        }
