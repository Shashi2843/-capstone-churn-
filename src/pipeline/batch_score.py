"""
Batch scoring pipeline
"""
import argparse
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.predict import batch_predict, load_model
from src.utils.config import MODEL_FILE


def main(input_file: str, output_file: str):
    """
    Score a batch of customer data.
    
    Args:
        input_file: Path to input parquet/csv file
        output_file: Path to save scored file
    """
    print(f"Loading model from {MODEL_FILE}...")
    model = load_model(MODEL_FILE)
    
    print(f"Scoring data from {input_file}...")
    results = batch_predict(model, input_file, output_file)
    
    print(f"✓ Scoring complete!")
    print(f"  Scored {len(results)} records")
    print(f"  Churn rate in batch: {results['churn_prediction'].mean():.2%}")
    print(f"  Results saved to {output_file}")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Batch score customer data')
    parser.add_argument('--in', dest='input_file', required=True, 
                       help='Input parquet/csv file')
    parser.add_argument('--out', dest='output_file', required=True,
                       help='Output parquet/csv file')
    
    args = parser.parse_args()
    main(args.input_file, args.output_file)
