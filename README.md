# MLE501.9 - House Price Prediction Project (Semester 2)

This project implements a Machine Learning model to predict house prices based on various features. It utilizes **Linear Regression** as the core algorithm and leverages **MLflow** for experiment tracking and model management. The prediction service is exposed via a **FastAPI** application and can be containerized using **Docker**.

## Project Overview

The goal of this project is to provide accurate house price estimates based on input features such as area, number of bedrooms, bathrooms, stories, and various amenities (e.g., air conditioning, parking, etc.). The system includes:

1.  **Model Training Pipeline**: Analyzing data, preprocessing features (encoding, scaling), training a Linear Regression model, and logging metrics/artifacts to MLflow.
2.  **Prediction API**: A RESTful API built with FastAPI to serve real-time predictions.
3.  **Docker Support**: A Dockerfile to containerize the application for consistent deployment.

## Project Structure

```
MLE501.9-Semester-2/
├── MODEL/
│   ├── app.py                  # FastAPI application for serving predictions
│   ├── train_with_mlflow.py    # Script to train the model and log to MLflow
│   ├── Dockerfile              # Docker configuration for the API
│   ├── src/                    # Source code for data processing and model logic
│   ├── prediction_log.txt      # Log file for API predictions
│   └── ... (serialized models: .pkl files)
├── data/                       # Dataset directory (e.g., Housing.csv)
├── TestDB/                     # Database testing directory
└── README.md                   # Project documentation
```

## Prerequisites

-   Python 3.10+
-   Docker (optional, for containerized deployment)

## Installation & Setup

### 1. Local Setup

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Create a virtual environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies**:
    Dependencies are listed in `MODEL/Dockerfile`. You can install them manually:
    ```bash
    pip install fastapi uvicorn scikit-learn pandas numpy joblib mlflow
    ```

### 2. Docker Setup

1.  **Build the Docker image**:
    Navigate to the `MODEL` directory:
    ```bash
    cd MLE501.9-Semester-2/MODEL
    docker build -t house-price-prediction .
    ```

2.  **Run the Docker container**:
    ```bash
    docker run -p 8000:8000 house-price-prediction
    ```

## Usage

### Training the Model

To train the model and track experiments with MLflow, run the following command from the `MODEL` directory:

```bash
cd MLE501.9-Semester-2/MODEL
python train_with_mlflow.py
```

This script will:
1.  Load data from `../data/Housing.csv`.
2.  Preprocess features (OneHotEncoding for categorical, StandardScaler for numerical).
3.  Train a Linear Regression model.
4.  Log RMSE and R2 metrics to MLflow.
5.  Save the model and preprocessing artifacts (`house_price_model.pkl`, `scaler.pkl`, `encoder.pkl`).

### Running the API

To start the FastAPI server locally:

```bash
cd MLE501.9-Semester-2/MODEL
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`.

### Making Predictions

You can test the API using `curl` or by navigating to the interactive documentation at `http://localhost:8000/docs`.

**Example Request:**

**Endpoint:** `POST /predict`

**Request Body (JSON):**
```json
{
  "area": 7420,
  "bedrooms": 4,
  "bathrooms": 2,
  "stories": 3,
  "mainroad": "yes",
  "guestroom": "no",
  "basement": "no",
  "hotwaterheating": "no",
  "airconditioning": "yes",
  "parking": 2,
  "prefarea": "yes",
  "furnishingstatus": "furnished"
}
```

**Example Response:**
```json
{
  "predicted_price": 8540000.0
}
```

## MLflow Integration

Experiments are tracked using MLflow. To view the MLflow UI and explore training runs:

```bash
mlflow ui
```

This will start the MLflow server (usually at `http://localhost:5000`), where you can compare different runs, view metrics, and download artifacts.