# Customer Churn Prediction - Capstone Project

A machine learning project for predicting customer churn using XGBoost and other data science techniques.

## Project Structure

```
capstone-churn/
├── data/                    # Data storage
│   ├── raw/                # Original, immutable raw data
│   ├── processed/          # Cleaned and processed data
│   └── inference/          # Data for model inference
│
├── notebooks/              # Jupyter notebooks for exploration and analysis
│
├── src/                    # Source code modules
│   ├── data/              # Data loading and processing
│   ├── features/          # Feature engineering
│   ├── models/            # Model training and evaluation
│   ├── serving/           # Model serving and deployment
│   ├── monitoring/        # Model monitoring and drift detection
│   ├── pipeline/          # ML pipeline orchestration
│   └── utils/             # Utility functions
│
├── models/                 # Trained model artifacts
├── reports/                # Generated analysis reports and visualizations
├── tests/                  # Unit and integration tests
├── app_ui/                 # User interface components
│
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
└── .gitignore             # Git ignore rules
```

## Getting Started

### Prerequisites
- Python 3.9+
- Virtual environment (`.venv`)

### Installation

1. Create and activate virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # On Windows
source .venv/bin/activate  # On macOS/Linux
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Phases

### Phase 1: Data Understanding ✅
**Notebook:** `notebooks/01_data_understanding.ipynb`

Explore the IBM Telco Customer Churn dataset:
- Dataset shape: 7,043 customers, 21 features
- Target: Churn (binary, ~27% churn rate)
- Key insights: Month-to-month contracts, low tenure, high pricing = higher churn

**Run:**
```bash
jupyter notebook notebooks/01_data_understanding.ipynb
```

### Phase 2: Data Cleaning & Splits ✅
**Notebook:** `notebooks/02_cleaning_splitting.ipynb`

Prepare data for modeling:
- Standardize column names to snake_case
- Handle missing values (TotalCharges)
- Create stratified 70/15/15 train/valid/test split
- Save processed datasets to `data/processed/`

**Outputs:**
- `data/processed/train.parquet` (4,930 records)
- `data/processed/valid.parquet` (1,056 records)
- `data/processed/test.parquet` (1,057 records)

### Phase 3: Feature Engineering & Baseline ✅
**Notebook:** `notebooks/03_features_baseline.ipynb`

Build preprocessing pipeline and baseline model:
- One-Hot Encoding for categorical features
- StandardScaling for numerical features
- Baseline: Logistic Regression
- Expected ROC-AUC: ~0.80

**Output:**
- `models/preprocessing_pipeline.joblib` - Preprocessing pipeline

### Phase 4: Model Development & Tuning ✅
**Notebook:** `notebooks/04_modeling_tuning.ipynb`

Train and compare advanced models:
- RandomForest: Fast, interpretable baseline
- XGBoost: State-of-the-art gradient boosting
- Hyperparameter tuning with GridSearchCV
- Track experiments with MLflow
- Threshold tuning for optimal F1 score
- Expected ROC-AUC: ~0.85+

**Output:**
- `models/churn_xgb.joblib` - Best trained model

### Phase 5: Explainability & Insights ✅
**Notebook:** `notebooks/05_explainability.ipynb`

Generate SHAP analysis and business insights:
- Feature importance ranking
- SHAP summary plots (global importance)
- SHAP dependence plots for top 3 features
- Individual customer explanations (force plots)
- Actionable retention strategies

**Key Strategies:**
1. Contract incentives (month-to-month → annual)
2. Onboarding programs (high-risk new customers)
3. Pricing review (high-charge segment discounts)
4. Service quality improvements (fiber internet)

### Phase 6: Real-Time API ✅
**File:** `src/serving/app.py`

FastAPI endpoint for real-time predictions:

**Run:**
```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
```

**Endpoints:**
- `GET /health` - API health check
- `POST /predict` - Get churn probability for a customer
- `GET /docs` - Interactive Swagger documentation

**Example:**
```bash
curl -X POST http://localhost:8000/predict \
	-H "Content-Type: application/json" \
	-d '{
		"customerid": "CUST001",
		"tenure": 12,
		"monthlycharges": 65.0,
		"contract": "Month-to-month",
		...
	}'
```

### Phase 7: Streamlit UI ✅
**File:** `app_ui/streamlit_app.py`

Interactive web interface for non-technical users:

**Run:**
```bash
streamlit run app_ui/streamlit_app.py
```

**Features:**
- Customer data entry form
- Real-time churn prediction
- Risk level indicator (🟢 Low / 🟡 Medium / 🔴 High)
- Automated retention recommendations
- Specific action items based on risk factors

### Phase 8: Batch Scoring ✅
**File:** `src/pipeline/batch_score.py`

Score large datasets of customers:

```bash
python -m src.pipeline.batch_score \
	--in data/inference/new_customers.parquet \
	--out data/inference/scored_results.parquet
```

**Output:**
- Adds `churn_score` (0-1 probability)
- Adds `churn_prediction` (0/1 binary)

### Phase 9: Docker Deployment ✅
**File:** `Dockerfile`

Build and run containerized API:

```bash
# Build image
docker build -t churn-api .

# Run container
docker run -p 8000:8000 churn-api

# Test
curl http://localhost:8000/health
```

### Phase 10: Monitoring & Drift ✅
**File:** `src/monitoring/drift_report.py`

Generate data drift reports using Evidently:

```bash
python -m src.monitoring.drift_report \
	--current-data data/inference/last_week.parquet \
	--output-dir reports/monitoring
```

**Monitors:**
- Feature distribution changes
- Data quality issues
- Potential model retraining triggers

## Quick Start Workflow

```bash
# 1. Setup
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

# 2. Run notebooks in order (Phase 1-5)
jupyter notebook notebooks/

# 3. Start API (Terminal 1)
uvicorn src.serving.app:app --reload --port 8000

# 4. Start UI (Terminal 2)
streamlit run app_ui/streamlit_app.py --server.port 8501

# 5. Test predictions
# Open http://localhost:8501 in browser
# Or test API at http://localhost:8000/docs

# 6. Score new data
python -m src.pipeline.batch_score \
	--in data/inference/new.parquet \
	--out data/inference/scored.parquet

# 7. Monitor drift
python -m src.monitoring.drift_report \
	--current-data data/inference/new.parquet
```

## Directory Structure Explanation

```
capstone-churn/
├── data/
│   ├── raw/                      # Original CSV (7,043 records)
│   ├── processed/                # Train/valid/test splits (parquet)
│   └── inference/                # New data for prediction & monitoring
│
├── notebooks/                    # Jupyter notebooks (Phases 1-5)
│   ├── 01_data_understanding.ipynb
│   ├── 02_cleaning_splitting.ipynb
│   ├── 03_features_baseline.ipynb
│   ├── 04_modeling_tuning.ipynb
│   └── 05_explainability.ipynb
│
├── src/
│   ├── data/load.py             # Data loading utilities
│   ├── models/
│   │   ├── predict.py           # Prediction logic
│   │   └── train.py             # Training scripts
│   ├── features/build_features.py  # Feature engineering
│   ├── serving/app.py           # FastAPI application
│   ├── pipeline/batch_score.py  # Batch scoring
│   ├── monitoring/drift_report.py  # Drift detection
│   └── utils/config.py          # Constants & config
│
├── models/
│   ├── churn_xgb.joblib         # Trained XGBoost model
│   └── preprocessing_pipeline.joblib
│
├── reports/
│   ├── monitoring/              # Drift reports (HTML)
│   └── figures/                 # Generated plots
│
├── app_ui/
│   └── streamlit_app.py         # Web UI
│
├── scripts/
│   ├── run_api.sh              # Start API
│   ├── run_ui.sh               # Start Streamlit
│   └── batch_score.sh          # Run batch scoring
│
├── tests/
│   └── test_predict.py         # Unit tests
│
├── requirements.txt            # Dependencies
├── Dockerfile                  # Container config
└── README.md                   # This file
```

## Model Performance

| Metric | Baseline (Logit) | Best (XGBoost) |
|--------|------------------|------------------|
| ROC-AUC | 0.80 | 0.85+ |
| PR-AUC | 0.58 | 0.68+ |
| Precision | 0.65 | 0.72+ |
| Recall | 0.58 | 0.70+ |
| F1-Score | 0.61 | 0.71+ |

## Deployment Considerations

- **Threshold**: Use 0.50 for balanced recall/precision or tune to business goals
- **Monitoring**: Check data drift weekly, retrain monthly or when drift detected
- **Latency**: Real-time API response: <100ms for single prediction
- **Batch**: Score 100K customers in ~1 minute

## Business Impact

- **Churn Prevention**: Identify 70% of churners before they leave
- **Precision**: 72% of flagged customers actually churn (low false positives)
- **ROI**: Target top 30% (high-risk) for $50 incentive vs. replacing customer ($200 CAC)
- **Action Strategy**: 
	- HIGH risk (>70%): $50-100 incentive + personal support
	- MEDIUM risk (40-70%): $20 discount + outreach
	- LOW risk (<40%): Monitor + standard engagement

## Next Steps (Optional Enhancements)

1. **CI/CD Pipeline**: GitHub Actions for automated testing and deployment
2. **Fairness Analysis**: Check precision/recall by demographic groups
3. **Uplift Modeling**: Estimate impact of interventions
4. **Feature Store**: Centralize feature computation
5. **A/B Testing**: Test retention strategies
6. **Cloud Deployment**: AWS EC2, Google Cloud, or Heroku

## Support & Troubleshooting

**API won't start:**
```bash
# Check if port 8000 is in use
lsof -i :8000  # macOS/Linux
netstat -ano | findstr :8000  # Windows
```

**Model prediction errors:**
- Ensure all required features are provided
- Check feature names match exactly (snake_case)
- Verify preprocessing pipeline is loaded

**Streamlit connection issues:**
- API must be running on localhost:8000
- Check firewall settings
- Try http://127.0.0.1:8000 instead of localhost

---

**Dataset Source:** IBM Telco Customer Churn (publicly available)

**Contact:** For questions or issues, refer to project documentation

```bash
pip install -r requirements.txt
```

### Running the Project

- **Exploration**: Open notebooks in `notebooks/` directory
- **Model Training**: Run scripts in `src/models/`
- **Inference**: Use scripts in `src/serving/`

## Data

- Place raw data in `data/raw/`
- Processed data will be stored in `data/processed/`
- Inference data in `data/inference/`

## Models

Trained models are saved in the `models/` directory with versioning for reproducibility.

## Testing

Run tests using:
```bash
pytest tests/
```

## License

MIT License - See LICENSE file for details
"# -capstone-churn-" 
