# End-to-End MLOps Pipeline for CI/CD Pipeline Failure Classification and Monitoring

## 1. Project Overview

This project implements an end-to-end Machine Learning Operations (MLOps) pipeline for classifying CI/CD pipeline failures using machine learning. The system integrates data preparation, model development, explainable AI, cloud-based training, automated testing, containerised deployment, performance monitoring and retraining recommendations.

**Module:** COM774 – MSc Artificial Intelligence  
**University:** Ulster University  
**Assessment:** Coursework 2

## 2. Project Objectives

- Classify CI/CD failures into 18 categories.
- Identify and reduce data leakage.
- Compare Logistic Regression and Random Forest models.
- Apply SHAP for model explainability.
- Perform cloud-based training using Microsoft Azure ML.
- Automate model training and testing using GitHub Actions.
- Deploy the selected model using FastAPI and Docker.
- Detect data drift and generate retraining recommendations.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Project implementation |
| Pandas and NumPy | Data processing |
| Scikit-learn | Machine learning |
| SHAP | Explainable AI |
| Microsoft Azure ML | Cloud-based model training |
| MLflow | Experiment tracking and model registration |
| Pytest | Automated testing |
| Git and GitHub | Version control |
| GitHub Actions | Continuous integration |
| FastAPI | REST API deployment |
| Docker | Containerisation |
| SciPy | Statistical drift detection |
| Matplotlib | Results visualisation |

## 4. Dataset

The project uses the CI/CD Pipeline Failures Dataset developed by Riaan Sendhav.

Original repository: https://github.com/riaansendhav-cmd/cicd-selfhealing-dataset

License: Creative Commons Attribution 4.0 International (CC BY 4.0).

The original processed dataset contained 7,777 records. Duplicate feature patterns and cross-dataset overlaps were removed to reduce data leakage.

| Dataset | Original records | Retained records |
|---|---:|---:|
| Training | 5,443 | 5,245 |
| Validation | 1,167 | 1,104 |
| Testing | 1,167 | 1,094 |
| Total | 7,777 | 7,443 |

The final model uses 93 input features and predicts 18 failure categories.

## 5. System Architecture

```text
CI/CD Failure Dataset
         |
Data Preparation and Leakage Control
         |
Machine Learning Model Training
         |
Model Evaluation and Selection
         |
SHAP Explainability
         |
Azure ML Training and MLflow Registration
         |
GitHub Actions and Automated Testing
         |
FastAPI and Docker Deployment
         |
Performance and Data Drift Monitoring
         |
Retraining Recommendation
```

## 6. Model Development

Two machine learning algorithms were implemented:

- Logistic Regression as the baseline model.
- Random Forest with class-balanced training.

Random Forest V2 was selected based on validation macro F1-score.

### Final Test Results

| Evaluation metric | Random Forest V2 |
|---|---:|
| Accuracy | 78.98% |
| Macro Precision | 81.35% |
| Macro Recall | 77.10% |
| Macro F1-score | 77.71% |

Macro-averaged metrics were used to account for class imbalance.

## 7. Explainable AI

SHAP was implemented to provide global feature importance and local prediction explanations. These explanations support the interpretation of Random Forest predictions and improve model transparency.

## 8. Microsoft Azure ML

The selected Random Forest model was trained using Microsoft Azure Machine Learning.

- Workspace: com774-mlops-2026
- Region: Sweden Central
- Compute: cicd-cpu-cluster
- Dataset version: 2
- Registered model: cicd-random-forest
- Model version: 1
- Model format: MLflow

Cloud training and model registration were completed successfully. Model serving was implemented locally using Docker rather than an Azure-hosted endpoint.

## 9. Continuous Integration and Automated Testing

GitHub Actions automates dependency installation, Python source validation, model training, automated testing and report generation.

Ten automated tests were implemented to verify:

- Dataset sizes and missing values.
- Target category consistency.
- Feature consistency.
- Cross-dataset overlap.
- Model availability.
- Prediction validity.
- Prediction probabilities.
- Minimum accuracy and macro F1 requirements.

All ten tests passed during the verified CI execution.

## 10. Model Deployment

The trained model is deployed using FastAPI and Docker.

Available API endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| / | GET | API information |
| /health | GET | Model health verification |
| /features | GET | Required input features |
| /predict | POST | Failure classification |

The Docker deployment successfully classified a validation sample as Image Management, matching its actual category, with a model confidence score of 67.03%.

Incomplete input requests were rejected successfully.

## 11. Model Monitoring and Retraining

The Kolmogorov–Smirnov statistic was used to detect feature distribution changes. Accuracy and macro F1-score were used to monitor model performance.

| Scenario | Drift percentage | Accuracy | Macro F1 | Retraining recommended |
|---|---:|---:|---:|---|
| Normal data | 0.00% | 78.80% | 77.02% | No |
| Mild simulated drift | 2.15% | 77.90% | 75.98% | No |
| Severe simulated drift | 46.24% | 17.21% | 17.89% | Yes |

Monitoring thresholds:

- Individual feature KS statistic: 0.20
- Overall drift percentage: 10%
- Minimum accuracy: 75%
- Minimum macro F1-score: 70%

The severe synthetic feature-corruption experiment successfully activated all three retraining alert conditions.

## 12. Installation and Execution

Clone the repository:

```bash
git clone https://github.com/MoulyashreeBR/MLOPS.git
cd MLOPS
```

Repository access is required.

Create a Python virtual environment:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install -r requirements-ci.txt
python -m pip install -r requirements-deployment.txt
python -m pip install matplotlib shap
```

Train the models:

```bash
python src/retrain_models.py
```

Evaluate the selected model:

```bash
python src/evaluate_final_model.py
```

Execute automated tests:

```bash
python -m pytest tests/test_model.py -v
```

Generate SHAP explanations:

```bash
python src/explain_model.py
```

Generate deployment files:

```bash
python deployment/export_category_map.py
python deployment/generate_sample.py
```

Start the local API:

```bash
python -m uvicorn deployment.app:app --host 127.0.0.1 --port 8000
```

Build the Docker image:

```bash
docker build -t cicd-mlops-api:v1 .
```

Run the Docker container:

```bash
docker run -d --name cicd-mlops-container -p 127.0.0.1:8001:8000 cicd-mlops-api:v1
```

Access the containerised Swagger interface:

http://127.0.0.1:8001/docs

Execute monitoring experiments:

```bash
python monitoring/monitor_model.py
python monitoring/stress_test.py
```

## 13. Project Limitations

- The dataset contains augmented and synthetic records.
- Exact duplicate feature patterns were removed, but near-duplicate patterns may remain.
- The curated test dataset was involved in overlap auditing.
- The model classifies observed failures rather than predicting future failure occurrence.
- Monitoring experiments use simulated incoming data rather than live production traffic.
- Monitoring thresholds are manually selected prototype values.
- Severe feature corruption requires data quality investigation before retraining.
- Retraining recommendations are automated, but model replacement is not.
- The deployed API requires preprocessed numerical features rather than raw log messages.
- Docker deployment is local, not an Azure-hosted production endpoint.

## 14. Future Improvements

- Real-time CI/CD log ingestion.
- Automated feature extraction from raw logs.
- Production monitoring and alert notifications.
- Automated retraining with model validation and approval.
- Azure-managed online endpoint deployment.
- Improved minority-class performance.
- Automated model version promotion and rollback.
- Extended integration testing for Docker and monitoring.

## 15. Conclusion

This project demonstrates an integrated MLOps lifecycle combining machine learning, explainability, cloud training, continuous integration, containerised deployment and monitoring. The experimental results demonstrate the importance of data quality, reproducibility, automated testing and post-deployment monitoring for reliable machine learning systems.

## 16. Dataset Reference

Sendhav, R. (2026). *CI/CD Pipeline Failures Dataset: A Benchmark for Self-Healing Pipeline Research.*

https://github.com/riaansendhav-cmd/cicd-selfhealing-dataset

Licensed under CC BY 4.0. Dataset attribution and modifications are documented in DATASET_LICENSE.md.