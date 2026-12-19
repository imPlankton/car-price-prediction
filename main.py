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
from pathlib import Path
from sklearn.tree import DecisionTreeRegressor

def load_data():
    return pd.read_csv('data/cars.csv')


def prepare_data(df):
    df = df.drop_duplicates()
    df = df.drop(columns = ["torque"])
    df = df.dropna(how="any")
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
    df = df.dropna(how="any")
    return df


def create_preprocessor(X):
    category_columns = X.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    number_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), category_columns),
            ("num", "passthrough", number_columns)
        ]
    )

    return preprocessor


def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


def main():
    df = load_data()
    df = prepare_data(df)

    X = df.drop(columns = ["name","selling_price"])
    y = df["selling_price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    preprocessor = create_preprocessor(X_train)

    linear_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression())
        ]
    )

    linear_model.fit(X_train, y_train)
    y_pred_linear = linear_model.predict(X_test)

    tree_regressor = DecisionTreeRegressor(
        random_state=42
    )

    tree_preprocessor = clone(preprocessor)
    tree_model = Pipeline(
        steps=[
            ("preprocessor", tree_preprocessor),
            ("regressor", tree_regressor)
        ]
    )
    tree_model.fit(X_train, y_train)
    y_pred_tree = tree_model.predict(X_test)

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

    evaluate_linear = evaluate_model(y_test, y_pred_linear)
    evaluate_tree = evaluate_model(y_test, y_pred_tree)
    evaluate_forest = evaluate_model(y_test, y_pred_forest)
    print(f"Linear Regression:{evaluate_linear}")
    print(f"Tree Regressor:{evaluate_tree}")
    print(f"Random Forest:{evaluate_forest}")
    Path("models").mkdir(exist_ok=True)
    joblib.dump(forest_model, "models/random_forest.joblib")
    results = pd.DataFrame({
        "Linear Regression": evaluate_linear,
        "Decision Tree": evaluate_tree,
        "Random Forest": evaluate_forest
    })
    print(results)
    results.to_csv("data/results.csv")


if __name__ == "__main__":
    main()
