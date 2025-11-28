import os
import torch
import wandb
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from tqdm import tqdm
import logging
from dotenv import load_dotenv

from data_pipeline import DataPipeline
from preprocessing import AudioPreprocessor
from model_inference import WhisperInference

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment
load_dotenv()

# Configuration
CONFIG = {
    'model_name': 'openai/whisper-small',
    'language': 'hi',  # Hindi
    'epochs': 3,
    'batch_size': 4,
    'learning_rate': 1e-5,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 4,
    'warmup_steps': 500,
}

# Initialize W&B
wandb.init(
    project="indic-asr-training",
    config=CONFIG,
    name=f"whisper-{CONFIG['language']}-finetune"
)


class IndicAudioDataset(Dataset):
    """Dataset for Indic language audio files"""
    
    def __init__(self, df, processor, preprocessor):
        self.df = df
        self.processor = processor
        self.preprocessor = preprocessor
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        try:
            # Load audio
            audio_dict = self.preprocessor.preprocess(row['path'])
            waveform = audio_dict['waveform']
            
            # Process with Whisper processor
            input_features = self.processor(
                waveform,
                sampling_rate=16000,
                return_tensors="pt"
            ).input_features[0]
            
            # Tokenize text
            labels = self.processor.tokenizer(
                row['text'],
                return_tensors="pt"
            ).input_ids[0]
            
            return {
                'input_features': input_features,
                'labels': labels,
            }
        
        except Exception as e:
            logger.error(f"Error loading sample {idx}: {e}")
            # Return dummy batch on error
            dummy_size = 128
            return {
                'input_features': torch.randn(80, dummy_size),
                'labels': torch.tensor([50257]),  # EOT token
            }


def train():
    """Main training loop"""
    
    # Load data
    logger.info("Loading dataset...")
    pipeline = DataPipeline(use_spark=False)  # Use single-machine for training
    
    # Replace 'dataset.csv' with your actual dataset path
    df = pipeline.load_audio_metadata('dataset/dataset.csv')
    df = pipeline.validate_audio_files(df)
    df = pipeline.filter_by_language(df, CONFIG['language'])
    df = pipeline.create_train_val_test_split(df, train_ratio=0.8, val_ratio=0.1)
    
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'val'].reset_index(drop=True)
    
    logger.info(f"Train samples: {len(train_df)}")
    logger.info(f"Val samples: {len(val_df)}")
    
    # Log dataset stats
    stats = pipeline.get_dataset_statistics(df)
    wandb.log({"dataset_stats": stats})
    
    # Load model & processor
    logger.info(f"Loading model: {CONFIG['model_name']}")
    processor = WhisperProcessor.from_pretrained(CONFIG['model_name'])
    model = WhisperForConditionalGeneration.from_pretrained(
        CONFIG['model_name']
    )
    model = model.to(CONFIG['device'])
    
    # Create datasets
    preprocessor = AudioPreprocessor()
    train_dataset = IndicAudioDataset(train_df, processor, preprocessor)
    val_dataset = IndicAudioDataset(val_df, processor, preprocessor)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=0,  # Set to 0 for compatibility
        pin_memory=True if CONFIG['device'] == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=0,
    )
    
    # Optimizer & scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=CONFIG['learning_rate']
    )
    
    num_training_steps = len(train_loader) * CONFIG['epochs']
    
    # Training loop
    logger.info("Starting training...")
    model.train()
    
    for epoch in range(CONFIG['epochs']):
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}")
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            input_features = batch['input_features'].to(CONFIG['device'])
            labels = batch['labels'].to(CONFIG['device'])
            
            # Forward pass
            outputs = model(
                input_features=input_features,
                labels=labels
            )
            loss = outputs.loss
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'avg_loss': total_loss / (batch_idx + 1)
            })
            
            # Log batch metrics
            if batch_idx % 10 == 0:
                wandb.log({
                    'batch_loss': loss.item(),
                    'learning_rate': optimizer.param_groups[0]['lr'],
                    'epoch': epoch + 1,
                    'batch': batch_idx,
                })
        
        # Validation
        logger.info("Running validation...")
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                input_features = batch['input_features'].to(CONFIG['device'])
                labels = batch['labels'].to(CONFIG['device'])
                
                outputs = model(
                    input_features=input_features,
                    labels=labels
                )
                val_loss += outputs.loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        avg_train_loss = total_loss / len(train_loader)
        
        logger.info(
            f"Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}, "
            f"Val Loss: {avg_val_loss:.4f}"
        )
        
        # Log epoch metrics
        wandb.log({
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
        })
        
        # Save checkpoint
        checkpoint_dir = f"checkpoints/epoch_{epoch+1}"
        os.makedirs(checkpoint_dir, exist_ok=True)
        model.save_pretrained(checkpoint_dir)
        processor.save_pretrained(checkpoint_dir)
        logger.info(f"Saved checkpoint to {checkpoint_dir}")
        
        model.train()
    
    # Save final model
    final_dir = 'models/whisper-indic-final'
    os.makedirs(final_dir, exist_ok=True)
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    
    logger.info(f"Saved final model to {final_dir}")
    
    # Finish W&B
    wandb.finish()


def evaluate():
    """Evaluate trained model on test set"""
    
    logger.info("Loading test set...")
    pipeline = DataPipeline(use_spark=False)
    
    df = pipeline.load_audio_metadata('dataset/dataset.csv')
    df = pipeline.validate_audio_files(df)
    df = pipeline.filter_by_language(df, CONFIG['language'])
    df = pipeline.create_train_val_test_split(df)
    
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    
    logger.info(f"Test samples: {len(test_df)}")
    
    # Load fine-tuned model
    logger.info("Loading fine-tuned model...")
    whisper = WhisperInference(model_name='base')
    
    # Run inference on test set
    results = []
    for idx, row in test_df.iterrows():
        result = whisper.transcribe(row['path'], language=CONFIG['language'])
        results.append({
            'reference': row['text'],
            'hypothesis': result['transcription'],
            'confidence': result['confidence'],
        })
    
    # Log results
    logger.info(f"Completed evaluation on {len(results)} samples")
    wandb.log({"evaluation_results": results})


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'evaluate':
        evaluate()
    else:
        train()
