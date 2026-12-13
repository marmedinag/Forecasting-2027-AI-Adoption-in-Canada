
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load clean data
df = pd.read_csv((REPO_ROOT / "data/processed/clean_ai_adoption.csv"))

# 2. Prepare features (X) and target (y)
X = pd.get_dummies(df[["year", "province", "industry"]], drop_first=True)
y = df["ai_adoption"]

# 3. Split 70% Train / 30% Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=7
)
print(f"Training rows (70%): {len(X_train)} | Test rows (30%): {len(X_test)}\n")

# 4. Define 5-Fold Cross-Validation and alpha grid to prevent overfitting
cv_folds = KFold(n_splits=5, shuffle=True, random_state=7)
alphas = np.logspace(-4, 2, 100)

# 5. Build pipelines (StandardScaler fits ONLY on training folds)
# 5. Build pipelines with cross-validation
models = {
    "OLS (Linear)": make_pipeline(
        StandardScaler(), LinearRegression()
    ),
    "Ridge": GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": alphas},
        cv=cv_folds,
        scoring="neg_mean_squared_error"
    ),
    "Lasso": GridSearchCV(
        make_pipeline(StandardScaler(), Lasso(max_iter=10000)),
        {"lasso__alpha": alphas},
        cv=cv_folds,
        scoring="neg_mean_squared_error"
    ),
    "ElasticNet": GridSearchCV(
        make_pipeline(StandardScaler(), ElasticNet(max_iter=10000)),
        {
            "elasticnet__alpha": alphas,
            "elasticnet__l1_ratio": [0.1, 0.5, 0.9, 1.0]
        },
        cv=cv_folds,
        scoring="neg_mean_squared_error"
    )
}

# 6. Train and evaluate each model on the 30% test set
results = []
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    preds = np.clip(pipe.predict(X_test), 0, 1)  # Keep predictions between 0 and 1
    
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)
    results.append({"Model": name, "Test_RMSE": rmse, "Test_R2": r2})

# 7. Print comparison table sorted by lowest RMSE
results_df = pd.DataFrame(results).sort_values(by="Test_RMSE", ascending=True)
print("--- Model Comparison on 30% Test Set ---")
print(results_df.to_string(index=False))