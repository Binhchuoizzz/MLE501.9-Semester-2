import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np



import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# 1. Đọc dữ liệu gốc
df = pd.read_csv('E:\Đầu tư\Tự học\IT\MSE PROJECT\Kỳ 2A\MLE501.9(Trí tuệ nhân tạo 1 Học máy)\data\Housing.csv')

# 2. Data Cleaning: Loại bỏ Outliers (đã xác định từ bước EDA)
def remove_outliers(data, columns):
    for col in columns:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        data = data[(data[col] >= Q1 - 1.5*IQR) & (data[col] <= Q3 + 1.5*IQR)]
    return data

df_cleaned = remove_outliers(df, ['price', 'area'])

# 3. Tách Biến mục tiêu (y) và Biến độc lập (X)
X = df_cleaned.drop('price', axis=1)
y = df_cleaned['price']

# 4. CHIA DỮ LIỆU (Train / Validation / Test)
# Bước 1: Chia tập gốc thành Train (80%) và Tập tạm thời (20%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Bước 2: Chia Tập tạm thời thành Validation và Test (mỗi tập 10% so với gốc)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

# 5. Preprocessing: ColumnTransformer (Chỉ Fit trên tập Train để tránh rò rỉ dữ liệu)
numeric_features = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
categorical_features = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 
                        'airconditioning', 'prefarea', 'furnishingstatus']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)
    ]
)

# Fit trên Train và Transform cho cả 3 tập
X_train_final = preprocessor.fit_transform(X_train)
X_val_final = preprocessor.transform(X_val)
X_test_final = preprocessor.transform(X_test)

# Hiển thị kết quả
print(f"Tổng số mẫu ban đầu: {len(df_cleaned)}")
print(f"Kích thước tập Train (để học): {X_train_final.shape[0]}")
print(f"Kích thước tập Validation (để chọn model): {X_val_final.shape[0]}")
print(f"Kích thước tập Test (để thi thật): {X_test_final.shape[0]}")

# 1. Bắt đầu một phiên ghi nhật ký trên MLflow
mlflow.set_experiment("Housing_Price_Prediction")

with mlflow.start_run(run_name="Random_Forest_Basic"):
    # 2. Định nghĩa tham số
    n_estimators = 100
    max_depth = 10
    
    # 3. Tạo Pipeline (Kết hợp bộ tiền xử lý đã làm ở bước trước và Model)
    # preprocessor là cái ColumnTransformer chúng ta đã định nghĩa
    full_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42))
    ])
    
    # 4. HUẤN LUYỆN (Training)
    full_pipeline.fit(X_train, y_train)
    
    # 5. Đánh giá nhanh trên tập Validation
    y_pred = full_pipeline.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2 = r2_score(y_val, y_pred)
    
    # 6. Log (Ghi lại) lên MLflow
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)
    
    # Lưu lại "bộ não" model
    mlflow.sklearn.log_model(full_pipeline, "model")
    
    print(f"Huấn luyện xong! R2: {r2:.4f}, RMSE: {rmse:.2f}")