import sqlite3
import pandas as pd

# Assume df is your cleaned DataFrame with columns:
# title, price_gbp, price_inr, rating, in_stock, category
# Example cleaned DataFrame
data = {
    "title": ["Book A", "Book B"],
    "price_gbp": [12.5, 45.17],
    "price_inr": [12.5 * 105.50, 45.17 * 105.50],
    "rating": [4, 5],
    "in_stock": [1, 0],
    "category": ["Travel", "Mystery"]
}
df = pd.DataFrame(data)

import sqlite3

conn = sqlite3.connect("books.db")
cursor = conn.cursor()

# Create tables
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
    print(f"\n--- {name} ---")
    for row in cursor.execute(q):
        print(row)

df_select_where = pd.read_sql(queries["select_where"], conn)
df_join = pd.read_sql(queries["join"], conn)

print(df_select_where.head())
print(df_join.head())

categories_df = pd.read_sql("SELECT * FROM categories;", conn)
books_df = pd.read_sql("SELECT * FROM books;", conn)

df_merge = pd.merge(books_df, categories_df, on="category_id")
df_merge = df_merge[["category_name", "title", "rating"]].sort_values(
    by=["category_name", "rating"], ascending=[True, False]
).head(10)

print(df_merge)
