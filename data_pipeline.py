import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, lit
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, ArrayType
from typing import List, Dict, Tuple
import os
import logging

logger = logging.getLogger(__name__)

class DataPipeline:
    """Data pipeline for Indic language ASR datasets using Pandas + PySpark"""
    
    def __init__(self, use_spark: bool = True):
        self.use_spark = use_spark
        if use_spark:
            self.spark = SparkSession.builder \
                .appName("IndicASRPipeline") \
                .config("spark.driver.memory", "4g") \
                .config("spark.executor.memory", "2g") \
                .getOrCreate()
    
    def load_audio_metadata(self, csv_path: str) -> pd.DataFrame:
        """Load audio dataset metadata with Pandas"""
        try:
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded metadata from {csv_path}: {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Failed to load metadata: {e}")
            raise
    
    def validate_audio_files(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove missing/corrupt audio files"""
        def file_exists(path):
            return os.path.exists(path)
        
        df['exists'] = df['path'].apply(file_exists)
        valid_df = df[df['exists'] == True].copy()
        removed = len(df) - len(valid_df)
        logger.info(f"Valid files: {len(valid_df)}/{len(df)} (removed {removed})")
        
        return valid_df.drop('exists', axis=1)
    
    def filter_by_language(self, df: pd.DataFrame, 
                          language: str) -> pd.DataFrame:
        """Filter dataset by language code"""
        filtered = df[df['language'] == language].copy()
        logger.info(f"Filtered to {language}: {len(filtered)} samples")
        return filtered
    
    def get_languages(self, df: pd.DataFrame) -> List[str]:
        """Get unique languages in dataset"""
        languages = df['language'].unique().tolist()
        return languages
    
    def create_train_val_test_split(self, df: pd.DataFrame, 
                                     train_ratio: float = 0.7,
                                     val_ratio: float = 0.15) -> pd.DataFrame:
        """Create train/val/test splits"""
        df = df.reset_index(drop=True)
        df['split'] = 'train'
        
        val_idx = int(len(df) * train_ratio)
        test_idx = int(len(df) * (train_ratio + val_ratio))
        
        df.loc[val_idx:test_idx, 'split'] = 'val'
        df.loc[test_idx:, 'split'] = 'test'
        
        split_counts = df['split'].value_counts().to_dict()
        logger.info(f"Split sizes: {split_counts}")
        
        return df
    
    def balance_by_language(self, df: pd.DataFrame, 
                           target_samples_per_lang: int = 100) -> pd.DataFrame:
        """Balance dataset by language (useful for multilingual training)"""
        balanced_dfs = []
        
        for lang in df['language'].unique():
            lang_df = df[df['language'] == lang]
            
            if len(lang_df) > target_samples_per_lang:
                lang_df = lang_df.sample(n=target_samples_per_lang)
            
            balanced_dfs.append(lang_df)
        
        balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        logger.info(f"Balanced dataset: {len(balanced_df)} samples")
        
        return balanced_df
    
    def spark_parallel_preprocessing(self, 
                                     df: pd.DataFrame,
                                     preprocess_fn) -> List[Dict]:
        """Use Spark for parallel audio preprocessing"""
        if not self.use_spark:
            logger.warning("Spark not initialized, processing sequentially")
            return [preprocess_fn(row) for _, row in df.iterrows()]
        
        try:
            spark_df = self.spark.createDataFrame(df)
            
            # Define UDF for preprocessing
            def process_row(path):
                try:
                    result = preprocess_fn(path)
                    return str(result)
                except Exception as e:
                    return None
            
            process_udf = udf(process_row, StringType())
            
            processed_df = spark_df.withColumn(
                'features',
                process_udf(col('path'))
            )
            
            return processed_df.select('path', 'features').collect()
        
        except Exception as e:
            logger.error(f"Spark processing failed: {e}")
            raise
    
    def create_batches(self, df: pd.DataFrame, 
                       batch_size: int = 32) -> List[pd.DataFrame]:
        """Create mini-batches for training"""
        batches = [
            df[i:i+batch_size].reset_index(drop=True)
            for i in range(0, len(df), batch_size)
        ]
        logger.info(f"Created {len(batches)} batches of size {batch_size}")
        return batches
    
    def get_dataset_statistics(self, df: pd.DataFrame) -> Dict:
        """Generate comprehensive dataset statistics"""
        stats = {
            'total_samples': len(df),
            'languages': df['language'].unique().tolist(),
            'num_languages': len(df['language'].unique()),
            'avg_duration': df['duration'].mean() if 'duration' in df else None,
            'duration_std': df['duration'].std() if 'duration' in df else None,
            'min_duration': df['duration'].min() if 'duration' in df else None,
            'max_duration': df['duration'].max() if 'duration' in df else None,
            'samples_per_language': df['language'].value_counts().to_dict(),
        }
        
        if 'split' in df.columns:
            stats['splits'] = df['split'].value_counts().to_dict()
        
        logger.info(f"Dataset stats: {stats}")
        return stats
    
    def export_to_csv(self, df: pd.DataFrame, output_path: str):
        """Export dataset to CSV"""
        df.to_csv(output_path, index=False)
        logger.info(f"Exported dataset to {output_path}")
    
    def create_audio_list_file(self, df: pd.DataFrame, 
                               output_path: str):
        """Create a simple list file for training (path, duration, language, text)"""
        with open(output_path, 'w') as f:
            for _, row in df.iterrows():
                line = f"{row['path']}|{row.get('duration', 0)}|{row['language']}|{row.get('text', '')}\n"
                f.write(line)
        logger.info(f"Created audio list file: {output_path}")
