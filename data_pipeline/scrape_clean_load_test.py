import requests
from bs4 import beautifulsoup4
import pandas as pd
import sqlite3
import os

# Ensure the output directory exists
os.makedirs("query_outputs", exist_ok=True)

# --- Scraping (simplified demo) ---
books = [
    {"title": "Book A", "price_raw": "£12.50", "star_rating_raw": "Four",
     "availability_raw": "In stock", "category": "Travel"},
    {"title": "Book B", "price_raw": "£45.17", "star_rating_raw": "Five",
     "availability_raw": "Out of stock", "category": "Mystery"}
]
df = pd.DataFrame(books)

# --- Cleaning ---
df["price_gbp"] = df["price_raw"].str.replace("£", "").astype(float)
rating_map = {"One":1,"Two":2,"Three":3,"Four":4,"Five":5}
df["rating"] = df["star_rating_raw"].map(rating_map)
df["in_stock"] = df["availability_raw"].str.contains("In stock", case=False).astype(int)
df["price_inr"] = df["price_gbp"] * 105.50  # fixed baseline conversion

# --- SQLite schema ---
conn = sqlite3.connect("books.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS categories (
    category_id INTEGER PRIMARY KEY AUTOINCREMENT,
    category_name TEXT UNIQUE NOT NULL
);
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS books (
    book_id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    price_gbp REAL NOT NULL,
    price_inr REAL NOT NULL,
    rating INTEGER NOT NULL,
    in_stock INTEGER NOT NULL,
    category_id INTEGER NOT NULL,
    FOREIGN KEY (category_id) REFERENCES categories(category_id)
);
""")

# Insert categories
for cat in df["category"].unique():
    cursor.execute("INSERT OR IGNORE INTO categories (category_name) VALUES (?)", (cat,))

# Insert books
for _, row in df.iterrows():
    cursor.execute("SELECT category_id FROM categories WHERE category_name = ?", (row["category"],))
    category_id = cursor.fetchone()[0]
    cursor.execute("""
        INSERT INTO books (title, price_gbp, price_inr, rating, in_stock, category_id)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (row["title"], row["price_gbp"], row["price_inr"], row["rating"], row["in_stock"], category_id))

conn.commit()

# --- Example queries ---
queries = {
    "select_where": "SELECT title, price_inr FROM books WHERE rating = 5;",
    "order_by_limit": "SELECT title, rating FROM books ORDER BY rating DESC LIMIT 10;",
    "distinct": "SELECT DISTINCT category_id FROM books;",
    "between": "SELECT title, price_gbp FROM books WHERE price_gbp BETWEEN 20 AND 40;",
    "join": """
        SELECT c.category_name, b.title, b.rating
        FROM books b
        JOIN categories c ON b.category_id = c.category_id
        ORDER BY c.category_name, b.rating DESC
        LIMIT 10;
    """
}

for name, q in queries.items():
    result = pd.read_sql(q, conn)
    result.to_csv(f"query_outputs/{name}.csv", index=False)

conn.close()