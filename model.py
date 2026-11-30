
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import silhouette_score, davies_bouldin_score



def prepare_data(X, columns=None):
    X = X.copy()
    X = X.drop(columns=["record_id", "shopper_id"], errors="ignore")

    for col in X.columns:
        values = X[col].astype(str).str.strip()

        clean_values = values.str.replace(
            r"[^0-9,.-]", "", regex=True
        )

        clean_values = clean_values.str.replace(
            ",", ".", regex=False
        )

        numeric = pd.to_numeric(clean_values, errors="coerce")

        if numeric.notna().mean() >= 0.6:
            X[col] = numeric
            X[col] = X[col].replace(
                [np.inf, -np.inf], np.nan
            )
            X[col] = X[col].fillna(
                X[col].median()
            ).fillna(0)
        else:
            X[col] = values.replace(
                ["nan", "", "None"], np.nan
            )
            X[col] = X[col].fillna("unknown")

    X = pd.get_dummies(X, dtype=int)

    if columns is not None:
        X = X.reindex(
            columns=columns,
            fill_value=0
        )

    return X


def clean_target(y):
    y = pd.Series(y).astype(str).str.strip()
    y = y.str.replace(r"[^0-9,.-]", "", regex=True)
    y = y.str.replace(",", ".", regex=False)
    return pd.to_numeric(y, errors="coerce")


def train_gridvolt(X_train, y_train):
    X_train = prepare_data(X_train)
    y_train = clean_target(y_train)

    valid = y_train.notna()
    X_train = X_train.loc[valid]
    y_train = y_train.loc[valid]

    columns = X_train.columns

    model = LinearRegression()
    model.fit(X_train, y_train)

    return model, columns


def predict_gridvolt(model, X_test):
    model, columns = model

    X_test = prepare_data(
        X_test, columns
    )

    predictions = model.predict(X_test)

    return np.array(predictions, dtype=float)


def train_shopsphere(X_train):
    X_train = prepare_data(X_train)

    columns = X_train.columns

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    model = KMeans(
        n_clusters=5,
        random_state=42,
        n_init=10
    )

    model.fit(X_train)

    return model, scaler, columns


def predict_shopsphere(model, X_test):
    model, scaler, columns = model

    X_test = prepare_data(
        X_test, columns
    )

    X_test = scaler.transform(X_test)

    predictions = model.predict(X_test)

    return np.array(predictions, dtype=int)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent


    print("\nGRIDVOLT TEST")

    data = pd.read_csv(
        folder / "gridvolt_substation_load.csv"
    )

    X = data.drop(
        columns=["peak_load_mw"]
    )

    y = clean_target(
        data["peak_load_mw"]
    )

    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    grid_model = train_gridvolt(
        X_train, y_train
    )

    grid_predictions = predict_gridvolt(
        grid_model, X_test
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test, grid_predictions
        )
    )

    print("First 10 predictions:")
    print(grid_predictions[:10])
    print("MAE:", mean_absolute_error(y_test, grid_predictions))
    print("RMSE:", rmse)
    print("R2 Score:", r2_score(y_test, grid_predictions))

    pd.DataFrame({
        "actual_load": y_test,
        "predicted_load": grid_predictions
    }).to_csv(
        folder / "gridvolt_predictions.csv",
        index=False
    )

    print("\nSHOPSPHERE TEST")

    data = pd.read_csv(
        folder / "shopsphere_shopper_profiles.csv"
    )

    X = data.drop(
        columns=["shopper_id"],
        errors="ignore"
    )

    X_train, X_test = train_test_split(
        X,
        test_size=0.2,
        random_state=42
    )

    shop_model = train_shopsphere(X_train)

    shop_predictions = predict_shopsphere(
        shop_model, X_test
    )

    print("First 10 cluster IDs:")
    print(shop_predictions[:10])

    print("Cluster counts:")
    print(
        pd.Series(shop_predictions)
        .value_counts()
        .sort_index()
    )

    model, scaler, columns = shop_model

    X_test_clean = prepare_data(
        X_test, columns
    )

    X_test_scaled = scaler.transform(
        X_test_clean
    )

    if len(np.unique(shop_predictions)) > 1:
        sample_size = min(
            2000, len(shop_predictions)
        )

        silhouette = silhouette_score(
            X_test_scaled,
            shop_predictions,
            sample_size=sample_size,
            random_state=42
        )

        db_score = davies_bouldin_score(
            X_test_scaled,
            shop_predictions
        )

        print("Silhouette Score:", round(silhouette, 4))
        print("Davies-Bouldin Score:", round(db_score, 4))

    pd.DataFrame({
        "cohort_id": shop_predictions
    }).to_csv(
        folder / "shopsphere_predictions.csv",
        index=False
    )

    print("\nBoth prediction files saved!")
