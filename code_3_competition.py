import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from lightgbm import LGBMRegressor

def preprocess_data(train_df, test_df):
    train_clean = train_df.drop(columns=["salary_mean_net"])
    df = pd.concat([train_clean, test_df], axis=0).reset_index(drop=True)

    # Пропуски/пустые значения
    not_specified = [" ", "[]", "не указано", "Не указано"]
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].replace(not_specified, np.nan)

    # Обработка/добавление новых признаков
    experience_map = {"Нет опыта": 0, "От 1 года до 3 лет": 1, "От 3 до 6 лет": 2, "Более 6 лет": 3}
    df["experience_years"] = df["experience_name"].map(experience_map).fillna(0)

    keywords = ["опыт", "обучение", "команда", "график", "ответственность"]
    for kw in keywords:
        df[f"has_{kw}"] = df["raw_description"].fillna("").str.lower().str.contains(kw).astype(int)

    df["desc_length"] = df["raw_description"].fillna("").str.len()
    df["num_skills"] = df["key_skills_name"].fillna("").str.split(",").apply(len)
    df["is_remote"] = df["schedule_name"].fillna("").str.contains("Удаленная", case=False).astype(int)
    df["is_shift_work"] = df["schedule_name"].fillna("").str.contains("Сменный", case=False).astype(int)
    df["is_full_time"] = df["employment_name"].fillna("").str.contains("Полная", case=False).astype(int)
    df["accept_handicapped"] = (df["accept_handicapped"] == "ИСТИНА").astype(int)
    df["accept_kids"] = (df["accept_kids"] == "ИСТИНА").astype(int)
    major_cities = ["Москва", "Санкт-Петербург", "Новосибирск", "Екатеринбург", "Казань"]
    df["is_major_city"] = df["unified_address_city"].isin(major_cities).astype(int)
    df["has_foreign_language"] = (df["if_foreign_language"].fillna("").str.len() > 0).astype(int)
    df["has_branded_desc"] = (~df["raw_branded_description"].isna()).astype(int)
    employer_counts = df["employer_name"].value_counts().to_dict()
    df["employer_vacancy_count"] = df["employer_name"].map(employer_counts).fillna(1)
    df["is_rare_employer"] = (df["employer_vacancy_count"] < 3).astype(int)

    # Обработка больших строковых признаков
    df["combined_text"] = (
            df["name"].fillna("") + " " +
            df["key_skills_name"].fillna("") + " " +
            df["lemmaized_wo_stopwords_raw_description"].fillna("")
    )
    tfidf = TfidfVectorizer(max_features=1000, min_df=2, ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(df["combined_text"]).toarray()
    tfidf_df = pd.DataFrame(tfidf_matrix, columns=[f"tfidf_{i}" for i in range(tfidf_matrix.shape[1])])

    cat_cols = ["unified_address_state", "employer_industries", "professional_roles_name", "specializations_profarea_name", "employer_name", "unified_address_city"]
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown").astype(str)
    generated_num_cols = [
        "desc_length", "num_skills", "experience_years", "is_remote",
        "is_shift_work", "is_full_time", "accept_handicapped", "accept_kids", "is_major_city",
        "has_foreign_language", "has_branded_desc", "employer_vacancy_count", "is_rare_employer",
    ] + [c for c in df.columns if c.startswith("has_")]
    df_numeric_and_cats = df[cat_cols + generated_num_cols]
    df_final = pd.concat([df_numeric_and_cats, tfidf_df], axis=1)
    df_final = df_final.loc[:, ~df_final.columns.duplicated()]

    # Разделение обратно на train и test
    len_train = len(train_df)
    X_train = df_final.iloc[:len_train].copy()
    X_test = df_final.iloc[len_train:].copy()
    y_train = train_df["salary_mean_net"].values
    return X_train, X_test, y_train, cat_cols

# Загрузка
df_train = pd.read_csv("train.csv")
df_test = pd.read_csv("test_x.csv")

# Предобработка
X_train, X_test, y_train, cat_features = preprocess_data(df_train, df_test)
y_train_log = np.log1p(y_train)

# Приведение к категориальным для LGBM
X_train_lgb = X_train.copy()
X_test_lgb = X_test.copy()
for col in cat_features:
    X_train_lgb[col] = X_train_lgb[col].astype("category")
    X_test_lgb[col] = X_test_lgb[col].astype("category")

# Обучение
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cb_test_preds = np.zeros(len(X_test))
lgb_test_preds = np.zeros(len(X_test))
for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    X_tr_cb, y_tr_log = X_train.iloc[train_idx], y_train_log[train_idx]
    X_va_cb, y_va_log = X_train.iloc[val_idx], y_train_log[val_idx]
    X_tr_lgb = X_train_lgb.iloc[train_idx]
    X_va_lgb = X_train_lgb.iloc[val_idx]
    cb_model = CatBoostRegressor(iterations=1500, learning_rate=0.05, depth=6, l2_leaf_reg=5, loss_function="MAE", eval_metric="MAPE", random_seed=42, task_type="CPU", verbose=0)
    lgb_model = LGBMRegressor(n_estimators=1200, learning_rate=0.04, max_depth=8, num_leaves=60, objective="regression_l1", metric="mape", random_state=42, n_jobs=-1, verbose=-1)
    cb_model.fit(X_tr_cb, y_tr_log, eval_set=(X_va_cb, y_va_log), cat_features=cat_features, early_stopping_rounds=100)
    lgb_model.fit(X_tr_lgb, y_tr_log, eval_set=[(X_va_lgb, y_va_log)], callbacks=[])
    cb_test_preds += np.expm1(cb_model.predict(X_test)) / kf.n_splits
    lgb_test_preds += np.expm1(lgb_model.predict(X_test_lgb)) / kf.n_splits

# Вывод
submission = pd.DataFrame({
    "id": df_test["id"].values,
    "salary_mean_net": cb_test_preds * 0.5 + lgb_test_preds * 0.5
})
submission.to_csv("result.csv", index=False)
