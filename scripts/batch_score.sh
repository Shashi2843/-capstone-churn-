#!/bin/bash
# Batch scoring script example

python -m src.pipeline.batch_score \
    --in data/inference/new_customers.parquet \
    --out data/inference/scored_$(date +%Y%m%d_%H%M%S).parquet
