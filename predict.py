import pandas as pd
import joblib

def load_model():
    return joblib.load('models/random_forest.joblib')


def predict_price(model, car_data):
    car_data = pd.DataFrame([car_data])
    prediction = model.predict(car_data)[0]
    return prediction


if __name__ == "__main__":
    car_data = {"year": 2015,
                "km_driven": 80000,
                "fuel": "Diesel",
                "seller_type": "Individual",
                "transmission": "Manual",
                "owner": "First Owner",
                "mileage": 23.4,
                "engine": 1248,
                "max_power": 74,
                "seats": 5,
                "mileage_unit": "kmpl",
                "brand": "Maruti",
                "model": "Swift"}
    model = load_model()

    price = predict_price(model, car_data)

    print(f"Predicted price: {price:.2f} INR")