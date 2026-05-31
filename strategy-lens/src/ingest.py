import sqlite3
from pypdf import PdfReader

conn = sqlite3.connect("data/strategy_lens.db")
cursor = conn.cursor()

def add_source(author, title):
    cursor.execute("""
    INSERT INTO sources (author, title, asset_class, strategy_type, date_added)
    VALUES (?, ?, ?, ?, ?)
    """, (author, title, None, None, "2026-05-21"))
    conn.commit()

def extract_text(file_path):
    x = 0
    text = []
    reader = PdfReader(file_path)
    number_of_pages = len(reader.pages)
    if x <= number_of_pages:
        for pages in reader.pages:
            text.append(pages.extract_text())
            x += 1
    return " ".join(text)
