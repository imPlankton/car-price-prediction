import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import clone
import joblib

df = pd.read_csv('data/cars.csv')

print(df.head(10))
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.isnull().sum())
print(df["fuel"].unique())
print(df.describe())
print(df.duplicated().sum())
print(df["selling_price"].min())
print(df["selling_price"].max())
print(df["selling_price"].mean())
print(df["fuel"].value_counts())
df = df.drop_duplicates()
print(df.shape)
print(df.duplicated().sum())
is_null = df.isnull().sum()
length = len(df)
print(is_null/length*100)
df = df.drop(columns = ["torque"])
df = df.dropna(how="any")
print(df.shape)
print(df.isnull().sum())
print(df[["mileage", "engine", "max_power"]].head(15))
df["engine"] = pd.to_numeric(
    df["engine"].str.split().str[0],
    errors="coerce"
)
df["mileage_unit"] = df["mileage"].str.split().str[1]
df["mileage"] = pd.to_numeric(
    df["mileage"].str.split().str[0],
    errors="coerce"
)
df["max_power"] = pd.to_numeric(
    df["max_power"].str.split().str[0],
    errors="coerce"
)
df["brand"] = df["name"].str.split().str[0]
df["model"] = df["name"].str.split().str[1]
print(df.isnull().sum())
df = df.dropna(how="any")
print(df.dtypes)
print(df.isnull().sum())
print(df.shape)
print(df[["mileage", "mileage_unit", "engine", "max_power"]].head(15))
print(df[["name", "brand", "model"]].head(20))
print(df["brand"].nunique())
print(df["model"].nunique())
print(df["mileage_unit"].value_counts())
print(df.dtypes)
print(df.shape)
X = df.drop(columns = ["name","selling_price"])
y = df["selling_price"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print(X_train.shape,X_test.shape,y_train.shape,y_test.shape)

category_columns = X.select_dtypes(
    include=["object", "string"]
).columns.tolist()

number_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()
print(category_columns)
print(number_columns)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), category_columns),
        ("num", "passthrough", number_columns)
    ]
)

linear_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

linear_model.fit(X_train, y_train)
y_pred = linear_model.predict(X_test)

print(y_pred[:10])
print(y_test.head(10))

results = pd.DataFrame({
    "Actual price": y_test.to_numpy(),
    "Predicted price": y_pred,
    "Absolute error": abs(y_test.to_numpy() - y_pred)
})

print(results.head(10))
print(results["Absolute error"].mean())

forest_regressor = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

new_preprocessor = clone(preprocessor)

forest_model = Pipeline(
    steps=[
        ("preprocessor", new_preprocessor),
        ("regressor", forest_regressor)
    ]
)

forest_model.fit(X_train, y_train)
y_pred_forest = forest_model.predict(X_test)

print("Linear Regression:")
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(round(mae, 2))
print(round(rmse, 2))
print(round(r2, 2))

print("Random Forest:")
mae_forest = mean_absolute_error(y_test, y_pred_forest)
rmse_forest = root_mean_squared_error(y_test, y_pred_forest)
r2_forest = r2_score(y_test, y_pred_forest)
print(round(mae_forest, 2))
print(round(rmse_forest, 2))
print(round(r2_forest, 2))

joblib.dump(forest_model, "models/random_forest.joblib")