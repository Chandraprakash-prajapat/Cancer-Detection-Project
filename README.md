# End-to-End Breast Cancer Detection using Machine Learning

<p align="center">
  <img src="images/cover.jpeg" alt="Project Overview" width="100%">
</p>

---
An end-to-end Machine Learning project that predicts whether a breast tumor is **Benign (B)** or **Malignant (M)** using the Breast Cancer Wisconsin Dataset.

The project covers data preprocessing, training multiple classifiers, logging model runs and evaluation metrics with MLflow, serving predictions through FastAPI, building a Streamlit frontend, containerizing the services with Docker Compose, and deployment on AWS EC2.

---

## Features

- Data preprocessing pipeline
- Train Logistic Regression, Decision Tree and Random Forest classifiers
- Log each training run, evaluation metrics and model artifacts with MLflow
- Inspect and compare logged experiment runs in MLflow
- FastAPI REST API for predictions
- Interactive Streamlit web application
- Dockerized backend and frontend
- Multi-container deployment using Docker Compose
- Deployment on AWS EC2

---

## Tech Stack

- Python 
- Scikit-learn
- Pandas
- NumPy 
- Machine Learning
- MLflow 
- FastAPI 
- Streamlit
- Docker
- Docker Compose
- AWS EC2 
- Git & GitHub |


## Architecture

```mermaid
flowchart TD
    A[Breast Cancer Wisconsin CSV] --> B[Data preprocessing pipeline]
    B --> C[Train classifiers]
    C --> D[Evaluate: accuracy, precision, recall, F1]
    D --> E[MLflow tracking]
    E --> F[Select model artifact]
    F --> G[FastAPI prediction endpoint]
    G --> H[Streamlit frontend]
    H --> I[Docker Compose]
    I --> J[AWS EC2 deployment]
```

The training script logs the Logistic Regression, Decision Tree and Random Forest pipelines to MLflow and writes a local `model_comparison.csv`. The FastAPI application selects the run with the highest malignant-class recall (F1-score breaks ties), unless `MLFLOW_MODEL_URI` is set explicitly. The Streamlit frontend sends the 30 tumor measurements to the API.

---

## Project Workflow

```text
Dataset
      │
      ▼
Data Preprocessing
      │
      ▼
Train Multiple Models
      │
      ▼
Model Evaluation
      │
      ▼
Log Metrics and Models to MLflow
      │
      ▼
Compare Experiment Runs
      │
      ▼
FastAPI Backend
      │
      ▼
Streamlit Frontend
      │
      ▼
Docker
      │
      ▼
AWS EC2 Deployment
```

---

## Model evaluation

The committed notebook contains an evaluation of a **Logistic Regression pipeline** on the Breast Cancer Wisconsin dataset (569 rows; 114 rows in the 20% test split). The notebook maps malignant (M) to class 1 and benign (B) to class 0, then uses an 80/20 train-test split with `random_state=42`.

| Metric | Saved notebook result |
|---|---:|
| Test accuracy | 97.37% |
| Precision (malignant as positive class) | 97.62% |
| Recall (malignant as positive class) | 95.35% |
| F1-score (derived from the saved confusion matrix) | 96.47% |
| 5-fold cross-validation mean accuracy | 98.07% |

Confusion matrix from the saved test run (rows = actual class, columns = predicted class; order B, M):

| Actual \\ Predicted | Benign (B) | Malignant (M) |
|---|---:|---:|
| Benign (B) | 70 | 1 |
| Malignant (M) | 2 | 41 |

**Important:** These figures describe only the Logistic Regression experiment saved in `notebooks/model.ipynb`; they are not a three-model comparison table, and they do not necessarily describe the model selected by the API. The separate `src/train.py` script trains Logistic Regression, Decision Tree and Random Forest on a stratified 80/20 split (`random_state=42`), then logs accuracy, malignant-class precision, recall and F1-score for each run. It also writes the actual results to `model_comparison.csv`. Run the script to generate the current comparison; do not treat the notebook's Logistic Regression numbers as the other models' results. Results are dataset- and split-dependent and are not clinical validation.

---

## Screenshots

<p align="center">
  <img src="images/app.png" alt="Application screenshot" width="80%">
</p>

| Docker setup | AWS EC2 deployment |
|---|---|
| ![Docker setup](images/docker.png) | ![AWS EC2 deployment](images/aws.png) |

---

##  Project Structure

```text
Cancer-Detection-Project/
├── data/Cancer_Data.csv
├── datapreprocessing/preprocess.py
├── images/                 # cover, app, Docker and AWS screenshots
├── notebooks/model.ipynb   # Logistic Regression evaluation notebook
├── src/train.py            # multi-model MLflow training script
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yaml
├── frontend.py             # Streamlit UI
├── main.py                 # FastAPI prediction API
├── requirements.txt
└── README.md
```

The MLflow tracking store (`mlruns/` and `mlflow.db`) is generated locally and ignored by Git; it is not included in this repository.

---

## Installation

Clone the repository

```bash
git clone https://github.com/Chandraprakash-prajapat/Cancer-Detection-Project.git
```

Move into the project directory

```bash
cd Cancer-Detection-Project
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate the virtual environment

Windows

```bash
.venv\Scripts\activate
```

Linux / macOS

```bash
source .venv/bin/activate
```

Install the required dependencies

```bash
pip install -r requirements.txt
```

---

## Run Locally

### Important MLflow model prerequisite

`mlruns/` and `mlflow.db` are generated locally and ignored by Git, so a fresh clone has no trained model. Train the models first from the repository root:

```bash
python src/train.py
```

This creates the MLflow tracking store, logs all three fitted preprocessing-plus-classifier pipelines under the `Cancer_Detection_Experiment` experiment, and writes `model_comparison.csv`. The API then automatically loads the run with the highest malignant-class recall, using F1-score as the tie-breaker. To select a specific logged model instead, set `MLFLOW_MODEL_URI` to its MLflow model URI (for example, `runs:/<run_id>/model`). You can also override `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME` when needed.

### Start the FastAPI Backend

```bash
uvicorn main:app --reload
```

### Start the Streamlit Frontend

```bash
streamlit run frontend.py
```

When running outside Docker, set the **Backend API URL** in the Streamlit sidebar to `http://127.0.0.1:8000/predict` (the default `http://cancer-backend:8000/predict` is the Docker Compose service address).

Frontend

```
http://localhost:8501
```

Backend API Documentation

```
http://localhost:8000/docs
```

---

## Run with Docker

First run `python src/train.py` on the host so the MLflow database and model artifacts exist in the project folder mounted into the backend container. Then build and start the application:

```bash
docker compose up --build -d
```

Check running containers

```bash
docker ps
```

View logs

```bash
docker compose logs -f
```

Stop the application

```bash
docker compose down
```

---

## AWS EC2 Deployment

The application is deployed on an AWS EC2 instance using Docker and Docker Compose.

Deployment steps:

- Launch an EC2 instance
- Configure Security Groups
- Connect using SSH
- Clone the GitHub repository
- Install Docker and Docker Compose
- Build Docker images
- Run containers using Docker Compose
- Access the application using the EC2 Public IP

---

## What I Learned

- Building an end-to-end Machine Learning application
- Data preprocessing and feature preparation
- Training Logistic Regression, Decision Tree and Random Forest models
- Evaluating classifiers with accuracy, precision, recall and F1-score
- Tracking model runs and metrics using MLflow
- Building REST APIs with FastAPI
- Developing interactive applications using Streamlit
- Containerizing applications with Docker
- Managing multiple containers using Docker Compose
- Deploying applications on AWS EC2
- Debugging deployment issues
- Using Git and GitHub for version control

---

## Future Improvements

- Improve the user interface
- Display prediction confidence score
- Add input validation
- Integrate model monitoring
- Deploy with a custom domain and HTTPS
- Automate deployment using GitHub Actions (CI/CD)

---

## Author

**Chandraprakash Prajapat**

GitHub: https://github.com/Chandraprakash-prajapat

LinkedIn: [Chandraprakash Prajapat](https://www.linkedin.com/in/chandraprakashprajapat/)

---

If you have any suggestions or ideas for improvement, i would be happy to hear them. 
