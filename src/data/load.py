"""
Data loading and handling utilities
"""
import pandas as pd
import os


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load raw data from CSV or Parquet file.
    
    Args:
        filepath: Path to data file
        
    Returns:
        pd.DataFrame: Loaded data
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    if filepath.endswith('.csv'):
        return pd.read_csv(filepath)
    elif filepath.endswith('.parquet') or filepath.endswith('.pq'):
        return pd.read_parquet(filepath)
    else:
        raise ValueError(f"Unsupported file format: {filepath}")


def save_data(df: pd.DataFrame, filepath: str, format: str = 'parquet') -> None:
    """
    Save DataFrame to file.
    
    Args:
        df: DataFrame to save
        filepath: Path to save to
        format: 'parquet' or 'csv'
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    if format == 'parquet':
        df.to_parquet(filepath, index=False)
    elif format == 'csv':
        df.to_csv(filepath, index=False)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    print(f"✓ Data saved to {filepath}")
