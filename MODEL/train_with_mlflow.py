import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ===== LOAD DATA =====
df = pd.read_csv("../data/Housing.csv")

X = df.drop("price", axis=1)
y = df["price"]

# ===== SPLIT FEATURE =====
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

# ===== ENCODE =====
encoder = OneHotEncoder(sparse_output=False, drop="first")
X_cat = encoder.fit_transform(X[categorical_features])

X_num = X[numerical_features].values
X_final = np.hstack([X_num, X_cat])

# ===== SPLIT =====
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y, test_size=0.2, random_state=42
)

# ===== SCALE =====
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===== TRAIN WITH MLFLOW =====
with mlflow.start_run():

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # ---- LOG ----
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)

    mlflow.sklearn.log_model(model, "model")

    joblib.dump(model, "house_price_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(encoder, "encoder.pkl")

    print("RMSE:", rmse)
    print("R2:", r2)
