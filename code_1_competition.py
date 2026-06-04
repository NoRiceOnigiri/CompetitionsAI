import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

def preprocess_data(df):
    df = df.copy()

    # Пропуски
    for col in df.columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Признаки
    df['MRT_log'] = np.log1p(df['MRT_distance'])
    df['House_Age_sq'] = df['House_Age'] ** 2
    df['MRT_sq'] = df['MRT_log'] ** 2
    d_lat = df['Latitude'] - 24.975  # Примерно координаты центра
    d_lon = df['Longitude'] - 121.54  # Примерно координаты центра
    df['dist_to_center_log'] = np.log1p(np.sqrt(d_lat ** 2 + d_lon ** 2))
    df['angle_to_center'] = np.arctan2(d_lat, d_lon)
    df['Time_Trend'] = (df['Transaction_Date'] - df['Transaction_Date'].min()) * 12
    df['age_mrt_inter'] = df['House_Age'] * df['MRT_log']
    df['stores_mrt_inter'] = df['Stores_count'] * df['MRT_log']

    return df.drop(['N', 'Transaction_Date', 'MRT_distance', 'Latitude', 'Longitude'], axis=1)

# Загрузка
train_df = pd.read_csv('prices_train.csv')
test_df = pd.read_csv('prices_test.csv')
train_df.columns = ['N', 'Transaction_Date', 'House_Age', 'MRT_distance', 'Stores_count', 'Latitude', 'Longitude', 'Price']
test_df.columns = ['N', 'Transaction_Date', 'House_Age', 'MRT_distance', 'Stores_count', 'Latitude', 'Longitude']

# Выбросы / Предобработка
Q1, Q3 = train_df['Price'].quantile(0.25), train_df['Price'].quantile(0.75)
train_df = train_df[(train_df['Price'] >= (Q1 - 1.5 * (Q3 - Q1))) & (train_df['Price'] <= (Q3 + 1.5 * (Q3 - Q1)))]

train_proc = preprocess_data(train_df)
test_proc = preprocess_data(test_df)
X = train_proc.drop('Price', axis=1)
y = np.log1p(train_proc['Price'])
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Маштабирование
scaler = RobustScaler()
X_train_scaled, X_val_scaled, X_test_scaled = scaler.fit_transform(X_train), scaler.transform(X_val), scaler.transform(test_proc)

# Предсказание
model = ElasticNetCV(
    l1_ratio=[0.5, 0.1, 0.15, 0.25, 0.3, 0.4, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1],
    alphas=[0.001, 0.01, 0.1, 1, 10, 100],
    cv=5, random_state=42
)
model.fit(X_train_scaled, y_train)
y_pred_log = model.predict(X_val_scaled)
y_pred = np.expm1(y_pred_log)
y_val_original = np.expm1(y_val)
final_preds = np.expm1(model.predict(X_test_scaled))

# Вывод
submission = pd.DataFrame(
    {'index': test_df['N'],
     'Y house price of unit area': final_preds}
)
submission.to_csv('result.csv', index=False)
