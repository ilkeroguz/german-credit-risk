import pandas as pd
from sklearn.calibration import cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.ensemble import VotingClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, make_scorer, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
import cloudpickle
from app.src.feature_utils import feature_engineering

# Veriyi yükle (Id sütununu çıkar)
df = pd.read_csv('C:\\docker_projects\\german credit risk\\app\\data\\german_credit_data.csv').drop(columns=['Id'])

# Feature engineering adımı
fe_transformer = FunctionTransformer(feature_engineering)

# Kategorik ve sayısal sütunlar
categorical_cols = df.select_dtypes(include='object').columns
numeric_cols = df.select_dtypes(exclude='object').columns

preprocessor = ColumnTransformer([
    ('num', SimpleImputer(strategy='mean'), make_column_selector(dtype_exclude='object')),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), make_column_selector(dtype_include='object'))
])

# Ana pipeline
full_pipeline = Pipeline(steps=[
    ('feature_engineering', fe_transformer),
    ('preprocessor', preprocessor),
    ('classifier', VotingClassifier([
        ('xgb', XGBClassifier(scale_pos_weight=0.7, eval_metric='logloss')),
        ('lgb', LGBMClassifier(min_child_samples=1)),
        ('catboost', CatBoostClassifier(verbose=0))  # w_bad and w_good should be defined based on class distribution
    ], voting='soft'))
])

# Train-test ayır
X = df.drop(columns=['Risk'])
y = df['Risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(y_train.head())
# Pipeline'ı eğit
full_pipeline.fit(X_train, y_train)

# Test doğruluğunu kontrol et
scoring = {
    'accuracy': 'accuracy',
    'balanced_accuracy': 'balanced_accuracy',
    'f1_macro': 'f1_macro',
    'roc_auc': make_scorer(roc_auc_score, needs_proba=True)
}

cv_results = cross_validate(full_pipeline, X_train, y_train, cv=5, scoring=scoring)
print("Accuracy (mean):", cv_results['test_accuracy'].mean())
print("F1 Score (mean):", cv_results['test_f1_macro'].mean())
print("ROC AUC (mean):", cv_results['test_roc_auc'].mean())
print("Balanced Accuracy (mean):", cv_results['test_balanced_accuracy'].mean())

y_pred = cross_val_predict(full_pipeline, X_train, y_train, cv=5)
print(classification_report(y_train, y_pred))

with open('final_model.pkl', 'wb') as f:
    cloudpickle.dump(full_pipeline, f)