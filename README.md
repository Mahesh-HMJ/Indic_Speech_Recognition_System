# Indic Speech Recognition Pipeline 🎙️

End-to-end Automatic Speech Recognition (ASR) system for 12+ Indian languages using Whisper, PyTorch, and Hugging Face.

## ✨ Features

- **Multilingual Support**: Hindi, Tamil, Telugu, Bengali, Gujarati, Kannada, Malayalam, Marathi, Punjabi, Urdu, and more
- **High Accuracy**: Powered by OpenAI's Whisper model
- **Data Pipeline**: Pandas + PySpark for efficient preprocessing
- **Production Ready**: FastAPI REST API with async support
- **ML Ops**: Weights & Biases integration for experiment tracking
- **GPU Optimized**: CUDA support for fast inference
- **Docker Ready**: One-command deployment

## 📋 Tech Stack

| Component | Technology |
|-----------|-----------|
| **ML Framework** | PyTorch 2.1, Transformers 4.35 |
| **Speech Recognition** | OpenAI Whisper |
| **API** | FastAPI, Uvicorn |
| **Data Processing** | Pandas, PySpark, librosa |
| **Feature Extraction** | MFCC, Mel-spectrograms, Zero-crossing rate |
| **Monitoring** | Weights & Biases, TensorBoard |
| **Deployment** | Docker, Docker Compose |
| **Version Control** | Git |

## 🚀 Quick Start

### 1. Clone & Setup

```bash
# Clone repository
git clone <your-repo-url>
cd indic-asr-pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your settings
# WANDB_API_KEY=your_key  (optional)
# WHISPER_MODEL=base
# DEVICE=cuda
```

### 3. Test Installation

```bash
# Test imports
python -c "from model_inference import WhisperInference; print('✓ Setup OK')"

# Run quick inference test
python test_inference.py
```

### 4. Start API Server

```bash
# Local development
uvicorn api:app --reload --host 0.0.0.0 --port 8000

# Visit http://localhost:8000/docs for interactive API docs
```

## 🐳 Docker Deployment

### Quick Start with Docker

```bash
# Build image
docker build -t indic-asr:latest .

# Run container
docker run -p 8000:8000 \
  -e DEVICE=cuda \
  -e WHISPER_MODEL=base \
  --gpus all \
  indic-asr:latest
```

### Docker Compose (Recommended)

```bash
# Set environment variables
export WANDB_API_KEY=your_key

# Start services
docker-compose up -d

# Check logs
docker-compose logs -f asr-api

# Stop services
docker-compose down
```

## 📚 API Endpoints

### 1. Transcribe Audio

```bash
curl -X POST "http://localhost:8000/transcribe" \
  -F "file=@audio.mp3" \
  -F "language=hi"
```

**Response:**
```json
{
  "transcription": "मेरा नाम राज है",
  "language": "hi",
  "confidence": 0.94,
  "segments": [
    {
      "start": 0.0,
      "end": 2.5,
      "text": "मेरा नाम",
      "confidence": 0.95
    }
  ],
  "inference_time_ms": 1234,
  "device": "cuda"
}
```

### 2. Detect Language

```bash
curl -X POST "http://localhost:8000/detect-language" \
  -F "file=@audio.mp3"
```

### 3. Translate to English

```bash
curl -X POST "http://localhost:8000/translate" \
  -F "file=@hindi_audio.mp3"
```

### 4. Health Check

```bash
curl http://localhost:8000/health
```

### 5. List Supported Languages

```bash
curl http://localhost:8000/languages
```

## 🏋️ Training & Fine-tuning

### Prepare Dataset

Your dataset should be in CSV format:

```csv
path,language,text,duration
/data/sample1.wav,hi,मेरा नाम राज है,2.5
/data/sample2.wav,ta,என் பெயர் இராஜ்,2.3
```

### Start Training

```bash
# Train model
python main.py

# Evaluate model
python main.py evaluate
```

## 📊 Weights & Biases Integration

Track your experiments with W&B:

```bash
# Set API key
export WANDB_API_KEY=your_wandb_key

# Run training with W&B logging
python main.py
```

View results at: `https://wandb.ai/your-username/indic-asr-training`

## 🔧 File Structure

```
indic-asr-pipeline/
├── api.py                    # FastAPI application
├── main.py                   # Training script
├── model_inference.py        # Whisper inference wrapper
├── preprocessing.py          # Audio preprocessing (librosa)
├── data_pipeline.py          # Pandas + PySpark pipeline
├── wandb_utils.py            # W&B utilities (optional)
├── requirements.txt          # Python dependencies
├── Dockerfile                # Docker configuration
├── docker-compose.yml        # Multi-service setup
├── .env.example              # Environment template
├── README.md                 # This file
├── data/                     # Dataset directory
├── models/                   # Trained models
├── checkpoints/              # Training checkpoints
└── tests/                    # Test files
```

## 💡 Usage Examples

### Python Script

```python
from model_inference import WhisperInference
from preprocessing import AudioPreprocessor

# Load model
whisper = WhisperInference(model_name="base")

# Transcribe
result = whisper.transcribe("audio.wav", language="hi")
print(f"Transcription: {result['transcription']}")
print(f"Confidence: {result['confidence']}")
```

### Data Pipeline

```python
from data_pipeline import DataPipeline
import pandas as pd

# Initialize pipeline
pipeline = DataPipeline()

# Load and process dataset
df = pipeline.load_audio_metadata("dataset.csv")
df = pipeline.validate_audio_files(df)
df = pipeline.filter_by_language(df, "hi")
df = pipeline.create_train_val_test_split(df)

# Get statistics
stats = pipeline.get_dataset_statistics(df)
print(stats)
```

### Audio Preprocessing

```python
from preprocessing import AudioPreprocessor

# Initialize preprocessor
preprocessor = AudioPreprocessor(sr=16000)

# Process audio
result = preprocessor.preprocess("audio.wav")
print(f"Duration: {result['duration']}s")
print(f"MFCC shape: {result['mfcc'].shape}")
print(f"Mel-spectrogram shape: {result['melspec'].shape}")
```

## 📈 Performance Metrics

- **Inference Speed**: ~1-3 seconds for 30-second audio (on GPU)
- **Model Sizes**:
  - Tiny: 39M
  - Base: 74M
  - Small: 244M
  - Medium: 769M
  - Large: 1550M

## 🔍 Supported Languages

| Code | Language | Code | Language |
|------|----------|------|----------|
| hi | Hindi (हिन्दी) | mr | Marathi (मराठी) |
| ta | Tamil (தமிழ்) | pa | Punjabi (ਪੰਜਾਬੀ) |
| te | Telugu (తెలుగు) | ur | Urdu (اردو) |
| bn | Bengali (বাংলা) | or | Odia (ଓଡ଼ିଆ) |
| gu | Gujarati (ગુજરાતી) | as | Assamese (অসমীয়া) |
| kn | Kannada (ಕನ್ನಡ) | | |
| ml | Malayalam (മലയാളം) | | |

## 🛠️ Troubleshooting

### CUDA Issues

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# If False, ensure NVIDIA drivers are installed
nvidia-smi
```

### Out of Memory

```bash
# Use smaller model
export WHISPER_MODEL=tiny

# Or reduce batch size
docker run ... -e BATCH_SIZE=2
```

### Audio Processing Issues

```bash
# Verify audio file
ffprobe audio.wav

# Convert to WAV if needed
ffmpeg -i audio.mp3 -acodec pcm_s16le -ar 16000 audio.wav
```

## 📚 References

- [Whisper Documentation](https://github.com/openai/whisper)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [FastAPI Docs](https://fastapi.tiangolo.com/)
- [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/indicvoices_r)
- [PySpark Guide](https://spark.apache.org/docs/latest/api/python/)

## 📄 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing`)
5. Open Pull Request

## 📧 Support

- Issues: GitHub Issues
- Discussions: GitHub Discussions
- Email: your-email@example.com

## 🎓 Citation

If you use this project in research, please cite:

```bibtex
@software{indic_asr_2024,
  title={Indic Speech Recognition Pipeline},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/indic-asr-pipeline}
}
```

---

**Happy transcribing! 🎙️🇮🇳**
