import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import cross_val_score, KFold


train = pd.read_csv("csvs/train.csv")
test = pd.read_csv("csvs/test.csv")

# sns.histplot(train["SalePrice"], kde=True)
# missing_percentage = (
#     train.isnull().mean() * 100
# ).sort_values(ascending=False)

# print(missing_percentage.head(20))


# plt.figure(figsize=(12, 6))

# missing_percentage.head(20).plot(kind="bar")

# plt.title("Missing Values Percentage")
# plt.ylabel("Percentage")
# plt.show()

# print("Duplicate rows:", train.duplicated().sum())

# print(
#     "Duplicate feature rows:",
#     train.drop(columns=["Id"]).duplicated().sum()
# )


# correlation = train.corr(numeric_only=True)

# target_correlation = correlation["SalePrice"]

# print(
#     target_correlation.sort_values(
#         ascending=False
#     ).head(15)
# )


# plt.figure(figsize=(10, 5))

# sns.scatterplot(
#     data=train,
#     x="GrLivArea",
#     y="SalePrice"
# )

# plt.title("Living Area vs House Price")
# plt.show()

# plt.figure(figsize=(10, 5))

# sns.boxplot(
#     data=train,
#     x="OverallQual",
#     y="SalePrice"
# )

# plt.title("Overall Quality vs House Price")
# plt.show()

X = train.drop(
    columns=["Id", "SalePrice", "LogSalePrice"],
    errors="ignore"
)

y = np.log(train["SalePrice"])

X_test = test.drop(columns=["Id"])






numeric_features = X.select_dtypes(
    include=np.number
).columns

categorical_features = X.select_dtypes(
    exclude=np.number
).columns

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Missing"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


models = {
    "Baseline": DummyRegressor(),
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=10),
    "Lasso": Lasso(alpha=0.0005, max_iter=20000),
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    scores = -cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error"
    )

    results[name] = scores.mean()

    print(f"{name}: {scores.mean():.5f}")


    results_df = pd.DataFrame(
    results.items(),
    columns=["Model", "Log RMSE"]
)

results_df = results_df.sort_values("Log RMSE")
print(results_df)


best_model_name = min(results, key=results.get)

print("Best model:", best_model_name)

final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", models[best_model_name])
])

final_model.fit(X, y)

log_predictions = final_model.predict(X_test)

predictions = np.exp(log_predictions)

print(predictions[:10])

submission = pd.DataFrame({
    "Id": test["Id"],
    "SalePrice": predictions
})

assert len(submission) == len(test)
assert submission["SalePrice"].notna().all()
assert np.isfinite(submission["SalePrice"]).all()
assert (submission["SalePrice"] > 0).all()

submission.to_csv(
    "csvs/submission.csv",
    index=False
)

print(submission.head())
print(submission.shape)