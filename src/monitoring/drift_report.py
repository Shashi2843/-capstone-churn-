"""
Data drift monitoring using Evidently
"""
import pandas as pd
import os
from datetime import datetime
from evidently.report import Report
from evidently.metrics import DataDriftPreset, DataQualityPreset

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.utils.config import TRAIN_DATA_FILE, REPORTS_DIR


def generate_drift_report(current_data_file: str, output_dir: str = REPORTS_DIR) -> str:
    """
    Generate data drift report comparing current data to training data.
    
    Args:
        current_data_file: Path to current inference data
        output_dir: Directory to save report
        
    Returns:
        str: Path to saved report
    """
    # Load reference (training) data
    ref_data = pd.read_parquet(TRAIN_DATA_FILE)
    
    # Load current data
    if current_data_file.endswith('.parquet'):
        curr_data = pd.read_parquet(current_data_file)
    else:
        curr_data = pd.read_csv(current_data_file)
    
    # Create report
    report = Report(metrics=[
        DataDriftPreset(),
        DataQualityPreset()
    ])
    
    report.run(
        reference_data=ref_data,
        current_data=curr_data
    )
    
    # Save report
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(output_dir, f"drift_report_{timestamp}.html")
    
    report.save_html(report_path)
    
    print(f"✓ Drift report saved to {report_path}")
    return report_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate data drift report")
    parser.add_argument(
        "--current-data",
        required=True,
        help="Path to current inference data (parquet/csv)"
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(REPORTS_DIR, "monitoring"),
        help="Output directory for report"
    )
    
    args = parser.parse_args()
    generate_drift_report(args.current_data, args.output_dir)
