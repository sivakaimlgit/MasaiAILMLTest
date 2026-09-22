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