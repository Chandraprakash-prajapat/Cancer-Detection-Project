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

The training script logs the Logistic Regression, Decision Tree and Random Forest runs to MLflow. The FastAPI application loads a selected logged model artifact; the Streamlit frontend sends the 30 tumor measurements to the API.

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

**Important:** These figures describe only the Logistic Regression experiment saved in `notebooks/model.ipynb`; they are not a three-model comparison table, and they do not necessarily describe the model currently configured in the API. The separate `src/train.py` script trains Logistic Regression, Decision Tree and Random Forest and logs accuracy, precision, recall and F1-score for each run to MLflow. Its actual per-model results should be read from those MLflow runs before publishing a model-by-model leaderboard. Results are dataset- and split-dependent and are not clinical validation.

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

`main.py` currently loads a model from a specific local MLflow artifact path under `mlruns/`. The `mlruns/` directory and `mlflow.db` are ignored by Git and are not present in a fresh clone. Running `src/train.py` creates new MLflow runs, but the model artifact ID in `main.py` must then be changed to the artifact generated by the selected run. Until that path is made configurable or resolved from MLflow automatically, a fresh clone is not a one-command deployment.

Train and log the classifiers first:

```bash
python src/train.py
```

Inspect the generated MLflow runs, select the intended model, and configure the matching model artifact path in `main.py` before starting the API.

### Start the FastAPI Backend

```bash
uvicorn main:app --reload
```

### Start the Streamlit Frontend

```bash
streamlit run frontend.py
```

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

Build and start the application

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
