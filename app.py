import streamlit as st
from predict import load_model, predict_price
from main import load_data, prepare_data

@st.cache_data
def get_data():
    return prepare_data(load_data())

df = get_data()

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

brands = sorted(df["brand"].unique())
st.title("Predykcja ceny samochodu używanego")

col1, col2 = st.columns(2)
with col1:
    brand = st.selectbox("Marka",brands)
    year = st.number_input("Rok produkcji",
                            min_value=1983, max_value=2020, value=2015)
    fuel = st.selectbox("Rodzaj paliwa",
                        ["Diesel", "Petrol", "LPG", "CNG"])
    engine = st.number_input("Pojemność silnika(cm^3)",
                             min_value=1,
                             value=1600)
    seats = st.number_input("Liczba miejsc",
                            min_value=2, max_value=20, value = 5)
    seller_type = st.selectbox("Typ sprzedawcy",
                    ['Individual', 'Dealer', 'Trustmark Dealer'])

if fuel in ["Diesel", "Petrol"]:
    mileage_unit = "kmpl"
else:
    mileage_unit = "km/kg"

filtered_df = df[df["brand"] == brand]
car_models = sorted(filtered_df["model"].unique())

with col2:
    car_model = st.selectbox("Model",car_models)
    km_driven = st.number_input("Przebieg(km)",
                            min_value=0, value=80000)
    max_power = st.number_input("Moc silnika(bhp)",
                                min_value=1.0, value = 100.0)
    transmission = st.selectbox("Skrzynia biegów",
                    ["Manual","Automatic"])
    mileage = st.number_input(f"Wydajność paliwowa ({mileage_unit})",
                              min_value=0.1, value=18.0)
    owner = st.selectbox("Status właściciela",
                  ['First Owner', 'Second Owner', 'Third Owner',
                   'Fourth & Above Owner', 'Test Drive Car'])

if st.button("Przewiduj cenę"):
    car_data = {"year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "seats": seats,
                "mileage_unit": mileage_unit,
                "brand": brand,
                "model": car_model}
    price = predict_price(model, car_data)
    st.success(f"Przewidywana cena: {price:,.2f} INR")
