import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import sys
sys.stdout.reconfigure(encoding='utf-8')


base_url = "http://books.toscrape.com/catalogue/category/books/"
categories = {
    "travel": "travel_2/index.html",
    "mystery": "mystery_3/index.html",
    "historical-fiction": "historical-fiction_4/index.html"
}

books = []

for category, path in categories.items():
    url = base_url + path
    while url:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, "html.parser")

        for book in soup.select("article.product_pod"):
            title = book.h3.a["title"]
            price = book.select_one("p.price_color").text.strip()
            star_rating = book.p["class"][1]   # e.g. "Three"
            availability = book.select_one("p.availability").text.strip()

            books.append({
                "title": title,
                "price_raw": price,
                "star_rating_raw": star_rating,
                "availability_raw": availability,
                "category": category
            })

        next_page = soup.select_one("li.next a")
        if next_page:
            url = base_url + path.replace("index.html", "") + next_page["href"]
        else:
            url = None

df = pd.DataFrame(books)

# --- Cleaning steps ---
# 1. Price: strip £ and any non-numeric characters, then convert to float
df["price_gbp"] = (
    df["price_raw"]
    .str.replace("£", "", regex=False)       # remove pound symbol
    .str.replace("[^0-9.]", "", regex=True)  # remove anything not digit or dot
    .astype(float)
)

# 2. Star rating: map text to integer
rating_map = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
df["rating"] = df["star_rating_raw"].map(rating_map)

# 3. Availability: boolean in_stock
df["in_stock"] = df["availability_raw"].str.contains("In stock", case=False)

# 4. Handle parsing failures
# If rating is NaN → impute with median
df["rating"] = df["rating"].fillna(df["rating"].median())
# If price_gbp is NaN → impute with median
df["price_gbp"] = df["price_gbp"].fillna(df["price_gbp"].median())

# 5. Add INR conversion (fixed rate)
GBP_TO_INR = 105.50
df["price_inr"] = df["price_gbp"] * GBP_TO_INR


# Final cleaned dataset
print(df.head())

# Save cleaned dataset
df.to_csv("books_cleaned.csv", index=False, encoding="utf-8")
