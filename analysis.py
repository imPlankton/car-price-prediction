import matplotlib.pyplot as plt
from main import load_data, prepare_data
import numpy as np
import  pandas as pd

df = load_data()
df = prepare_data(df)

print(df.shape)
print(df.describe())

plt.figure(figsize=(10, 6))

plt.hist(df["selling_price"]/1000000, bins=50, edgecolor="black")

plt.title("Rozkład cen samochodów używanych")
plt.xlabel("Cena samochodu (mln rupii)")
plt.ylabel("Liczba samochodów")

plt.tight_layout()
plt.savefig("plots/price_distribution.png", dpi=300)
plt.show()

plt.figure(figsize=(10, 6))

min_year = df["year"].min()
max_year = df["year"].max()

plt.hist(df["year"],
         bins=max_year - min_year + 1,
         range=(min_year - 0.5, max_year + 0.5),
         edgecolor="black")
plt.title("Rozkład lat produkcji samochodów")
plt.xlabel("Rok produkcji")
plt.ylabel("Liczba samochodów")

plt.tight_layout()
plt.savefig("plots/year_distribution.png", dpi=300)
plt.show()

brand_counts = df["brand"].value_counts().head(10)

plt.figure(figsize=(10, 6))

plt.bar(brand_counts.index, brand_counts.values,
        edgecolor="black")

plt.title("10 najczęściej występujących marek samochodów")
plt.xlabel("Marka samochodu")
plt.ylabel("Liczba samochodów")

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("plots/brand_distribution.png", dpi=300)
plt.show()

fuel_counts = df["fuel"].value_counts()

plt.figure(figsize=(10, 6))

plt.bar(fuel_counts.index, fuel_counts.values,
        edgecolor="black")

plt.title("Rozkład rodzajów paliwa")
plt.xlabel("Rodzaj paliwa")
plt.ylabel("Liczba samochodów")

plt.tight_layout()
plt.savefig("plots/fuel_distribution.png", dpi=300)
plt.show()

plt.figure(figsize=(10, 6))

plt.scatter(df["km_driven"], df["selling_price"] / 1000000,
            alpha=0.4, s=15)
plt.xlim(0, 400000)
plt.title("Zależność ceny samochodu od przebiegu")
plt.xlabel("Przebieg (km)")
plt.ylabel("Cena samochodu (mln rupii)")

plt.tight_layout()
plt.savefig("plots/price_mileage.png", dpi=300)
plt.show()

plt.figure(figsize=(10, 6))

plt.scatter(df["year"], df["selling_price"] / 1000000,
            alpha=0.4, s=15)

plt.title("Zależność ceny samochodu od roku produkcji")
plt.xlabel("Rok produkcji")
plt.ylabel("Cena samochodu (mln rupii)")

plt.tight_layout()
plt.savefig("plots/price_year.png", dpi=300)
plt.show()

numeric_data = df.select_dtypes(include=["number"])

correlation = numeric_data.corr()

plt.figure(figsize=(10, 8))

plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar()

plt.xticks(range(len(correlation.columns)),
           correlation.columns, rotation=45)

plt.yticks(range(len(correlation.columns)),
           correlation.columns)

plt.title("Macierz korelacji cech numerycznych")

plt.tight_layout()
for i in range(len(correlation)):
    for j in range(len(correlation)):
        value = correlation.iloc[i, j]
        plt.text(j, i, round(value, 2),
                 ha="center", va="center")
plt.savefig("plots/correlation_matrix.png", dpi=300)
plt.show()

plt.figure(figsize=(8, 6))

q1 = np.percentile(df["selling_price"],25)
q3 = np.percentile(df["selling_price"],75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
mask = (df["selling_price"] < lower) | (df["selling_price"] > upper)
outliers = df[mask]
percentage = len(outliers) / len(df) * 100
print(percentage)
print(outliers[["name", "year", "selling_price"]].head(20))
print(outliers["brand"].value_counts())
plt.boxplot(df["selling_price"] / 1000000)

plt.title("Wykres pudełkowy cen samochodów")
plt.ylabel("Cena samochodu (mln rupii)")
plt.xticks([1], ["Cena"])

plt.tight_layout()
plt.savefig("plots/price_boxplot.png", dpi=300)
plt.show()

results = pd.read_csv("data/results.csv", index_col=0)

plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)

plt.bar(results.columns, results.loc["MAE"],
        edgecolor="black")

plt.title("Średni błąd bezwzględny (MAE)")
plt.ylabel("Błąd (rupie)")
plt.xticks(rotation=30)

plt.subplot(1, 3, 2)

plt.bar(results.columns, results.loc["RMSE"],
        edgecolor="black")

plt.title("Pierwiastek błędu średniokwadratowego (RMSE)")
plt.ylabel("Błąd (rupie)")
plt.xticks(rotation=30)

plt.subplot(1, 3, 3)

plt.bar(results.columns, results.loc["R2"],
        edgecolor="black")

plt.title("Współczynnik determinacji (R^2)")
plt.ylabel("Wartość R^2")
plt.xticks(rotation=30)
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("plots/model_comparison.png", dpi=300)
plt.show()