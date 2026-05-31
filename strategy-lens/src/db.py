import sqlite3

conn = sqlite3.connect("data/strategy_lens.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS sources (
               id               INTEGER PRIMARY KEY,
               author           TEXT,
               title            TEXT,
               asset_class      TEXT,
               strategy_type    TEXT,
               date_added       TEXT
)""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS query_log (
    id             INTEGER PRIMARY KEY,
    query_text     TEXT,
    author_filter  TEXT,
    chunks_used    TEXT,
    response       TEXT,
    timestamp      TEXT
)""")

conn.commit()
conn.close()