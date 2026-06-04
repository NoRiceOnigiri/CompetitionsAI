import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.pipeline import Pipeline

def preprocess_data(df):
    df = df.copy()
    df = df.drop(columns=['name', 'id'])

    df.columns = [col.replace(' ', '_').lower() for col in df.columns]

    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = le.fit_transform(df[col].astype(str))

    return df

def train_model(data):
    X_group, Y_group = data.drop(columns=['depression']), data['depression']
    X_t, X_v, y_t, y_v = train_test_split(X_group, Y_group, test_size=0.2, random_state=42)

    pipe = Pipeline([
        ('scaler', RobustScaler()),
        ('log_reg', LogisticRegression(random_state=42, max_iter=1000))
    ])
    param_grid = {
        'log_reg__C': [0.01, 0.1, 1, 10, 100],
        'log_reg__class_weight': [None, 'balanced']
    }
    grid = GridSearchCV(pipe, param_grid, cv=5, scoring='accuracy')
    grid.fit(X_t, y_t)

    best_model = grid.best_estimator_
    return best_model.fit(X_group, Y_group)

# Загрузка/предобработка
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
train_proc = preprocess_data(train_df)
test_proc = preprocess_data(test_df)

# Разделение на 2 датасета
group_col = 'working_professional_or_student'
train_stud = train_proc[train_proc[group_col] == 0].copy()
train_work = train_proc[train_proc[group_col] == 1].copy()

# Обучение модели
model_stud = train_model(train_stud)
model_work = train_model(train_work)
idx_stud_test = test_proc[test_proc[group_col] == 0].index
idx_work_test = test_proc[test_proc[group_col] == 1].index
test_preds = pd.Series(index=test_proc.index, dtype=int)
test_preds.loc[idx_stud_test] = model_stud.predict(test_proc.loc[idx_stud_test])
test_preds.loc[idx_work_test] = model_work.predict(test_proc.loc[idx_work_test])

# Вывод
submission = pd.DataFrame({
    'id': test_df['id'] if 'id' in test_df.columns else test_df.index,
    'depression': test_preds.values
})
submission.to_csv('result.csv', index=False)


