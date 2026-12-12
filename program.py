


"""House Price Prediction System: data cleaning, feature engineering,
regression training, evaluation and plots. Run: python program.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED, OUT = 42, "outputs"
np.random.seed(SEED)


def generate_data(n=1200):
    locations = ["Downtown", "Suburb", "Rural", "Uptown", "Waterfront"]
    factors = {"Downtown": 1.35, "Suburb": 1, "Rural": .75,
               "Uptown": 1.2, "Waterfront": 1.5}
    df = pd.DataFrame({
        "area_sqft": np.random.normal(1800, 700, n).clip(400, 6000),
        "bedrooms": np.random.randint(1, 6, n),
        "bathrooms": np.random.randint(1, 4, n),
        "age_years": np.random.randint(0, 60, n),
        "location": np.random.choice(locations, n),
        "has_garage": np.random.randint(0, 2, n),
        "has_pool": np.random.choice([0, 1], n, p=[.85, .15]),
        "has_garden": np.random.randint(0, 2, n),
        "distance_to_city_km": np.random.exponential(8, n).clip(.5, 50)
    })
    price = (df.area_sqft * 120 + df.bedrooms * 8000 + df.bathrooms * 6000
             - df.age_years * 900 - df.distance_to_city_km * 1500
             + df.has_garage * 10000 + df.has_pool * 25000
             + df.has_garden * 7000)
    df["price"] = (price * df.location.map(factors)
                   + np.random.normal(0, 20000, n)).clip(30000, None)
    df.loc[np.random.choice(df.index, int(.03*n), False), "area_sqft"] = np.nan
    df.loc[np.random.choice(df.index, int(.02*n), False), "age_years"] = np.nan
    df = pd.concat([df, df.sample(15, random_state=SEED)], ignore_index=True)
    df.loc[np.random.choice(df.index, 5, False), "area_sqft"] = np.random.uniform(15000, 20000, 5)
    return df


def clean_data(df):
    df = df.drop_duplicates().copy()
    for col in ["area_sqft", "age_years"]:
        df[col] = df[col].fillna(df[col].median())
    for col in ["area_sqft", "price"]:
        q1, q3 = df[col].quantile([.25, .75])
        iqr = q3 - q1
        df = df[df[col].between(q1 - 3*iqr, q3 + 3*iqr)]
    return df.reset_index(drop=True)


def prepare_features(df):
    df = df.copy()
    df["amenity_score"] = df["has_garage"] + df["has_pool"] + df["has_garden"]
    df["rooms_total"] = df["bedrooms"] + df["bathrooms"]
    df["area_per_room"] = df["area_sqft"] / df["rooms_total"].replace(0, 1)
    df["age_category"] = pd.cut(df["age_years"], [-1, 5, 15, 30, 100],
                                labels=["new", "recent", "established", "old"])
    return pd.get_dummies(df, columns=["location", "age_category"], drop_first=True)


def evaluate(models, X_test, y_test):
    rows = []
    for name, model in models.items():
        pred = model.predict(X_test)
        rows.append({"Model": name, "MAE": mean_absolute_error(y_test, pred),
                     "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                     "R2": r2_score(y_test, pred)})
    results = pd.DataFrame(rows).sort_values("R2", ascending=False)
    print("\nMODEL RESULTS\n", results.to_string(index=False))
    return results


def save_plots(best, models, X_test, y_test, results, features):
    pred = best.predict(X_test)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(y_test, pred, alpha=.5)
    limits = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    ax[0].plot(limits, limits, "r--")
    ax[0].set(title="Actual vs Predicted", xlabel="Actual Price", ylabel="Predicted Price")
    ax[1].bar(results["Model"], results["R2"])
    ax[1].set(title="Model Comparison (R2)", ylabel="R2", ylim=(0, 1))
    plt.tight_layout()
    plt.savefig(f"{OUT}/model_evaluation.png", dpi=150)
    plt.close()
    imp = pd.Series(models["Random Forest"].feature_importances_, index=features)
    imp.nlargest(12).sort_values().plot(kind="barh", title="Top Feature Importances", figsize=(8, 5))
    plt.tight_layout()
    plt.savefig(f"{OUT}/feature_importance.png", dpi=150)
    plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = generate_data()
    raw.to_csv(f"{OUT}/house_data_raw.csv", index=False)
    data = prepare_features(clean_data(raw))
    data.to_csv(f"{OUT}/house_data_processed.csv", index=False)
    X, y = data.drop(columns="price"), data["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=SEED)
    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=12,
                                                random_state=SEED)
    }
    for model in models.values():
        model.fit(X_train, y_train)
    results = evaluate(models, X_test, y_test)
    results.to_csv(f"{OUT}/model_results.csv", index=False)
    best_name = results.iloc[0]["Model"]
    save_plots(models[best_name], models, X_test, y_test, results, X.columns)
    joblib.dump(models[best_name], f"{OUT}/best_model.pkl")
    joblib.dump(scaler, f"{OUT}/scaler.pkl")
    joblib.dump(list(X.columns), f"{OUT}/feature_columns.pkl")
    print(f"\nBest model: {best_name}\nResults saved in '{OUT}' folder.")


if __name__ == "__main__":
    main()
