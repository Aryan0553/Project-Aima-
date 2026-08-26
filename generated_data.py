import pandas as pd
import numpy as np

np.random.seed(42)

# 1 year of data
dates = pd.date_range(
    start="2025-01-01",
    end="2025-12-31",
    freq="D"
)

products = {
    "Laptop": {
        "base_sales": 8,
        "price": 60000
    },
    "Mobile": {
        "base_sales": 20,
        "price": 25000
    },
    "Headphones": {
        "base_sales": 30,
        "price": 3000
    },
    "Smart Watch": {
        "base_sales": 15,
        "price": 7000
    }
}

data = []

for date in dates:

    for product, info in products.items():

        base_sales = info["base_sales"]
        price = info["price"]

        # Growth
        trend = 1 + (
            (date - dates[0]).days * 0.0005
        )

        # Weekend
        weekend = (
            1.15
            if date.dayofweek >= 5
            else 1
        )

        # Festival / seasonal period
        season = (
            1.25
            if date.month in [10, 11, 12]
            else 1
        )

        # Random variation
        random_factor = np.random.normal(
            1,
            0.10
        )

        quantity = int(
            base_sales
            * trend
            * weekend
            * season
            * random_factor
        )

        quantity = max(
            quantity,
            1
        )

        revenue = quantity * price

        data.append([
            date,
            product,
            quantity,
            price,
            revenue
        ])


df = pd.DataFrame(
    data,
    columns=[
        "Date",
        "Product",
        "Quantity",
        "Price",
        "Revenue"
    ]
)


# Save dataset
df.to_csv(
    "data/sales.csv",
    index=False
)


print("================================")
print("DATASET CREATED SUCCESSFULLY")
print("================================")

print("Rows:", len(df))

print("Columns:", list(df.columns))

print("\nFirst 5 rows:")
print(df.head())

print("\nSaved to:")
print("data/sales.csv")