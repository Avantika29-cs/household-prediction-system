from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained files
model = joblib.load("outputs/best_model.pkl")
scaler = joblib.load("outputs/scaler.pkl")
feature_columns = joblib.load("outputs/feature_columns.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    if request.method == "POST":

        try:
            area = float(request.form["area"])
            bedrooms = int(request.form["bedrooms"])
            bathrooms = int(request.form["bathrooms"])
            age = float(request.form["age"])
            location = request.form["location"]
            distance = float(request.form["distance"])

            garage = int(request.form["garage"])
            pool = int(request.form["pool"])
            garden = int(request.form["garden"])

            if area <= 0 or bedrooms < 1 or bathrooms < 1:
                raise ValueError("Please enter valid house details.")

            if age < 0 or distance < 0:
                raise ValueError("Age and distance cannot be negative.")

            # Create input dataframe
            data = pd.DataFrame([{
                "area_sqft": area,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "age_years": age,
                "location": location,
                "has_garage": garage,
                "has_pool": pool,
                "has_garden": garden,
                "distance_to_city_km": distance
            }])

            # Feature engineering
            data["amenity_score"] = (
                data["has_garage"]
                + data["has_pool"]
                + data["has_garden"]
            )

            data["rooms_total"] = (
                data["bedrooms"] + data["bathrooms"]
            )

            data["area_per_room"] = (
                data["area_sqft"] /
                data["rooms_total"].replace(0, 1)
            )

            data["age_category"] = pd.cut(
                data["age_years"],
                bins=[-1, 5, 15, 30, 100],
                labels=["new", "recent", "established", "old"]
            )

            data = pd.get_dummies(
                data,
                columns=["location", "age_category"],
                drop_first=True
            )

            # Match training features
            data = data.reindex(
                columns=feature_columns,
                fill_value=0
            )

            # Scale input
            scaled_data = scaler.transform(data)

            # Predict price
            result = model.predict(scaled_data)[0]

            prediction = round(result, 2)

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)