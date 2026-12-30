"""MSSQL_DSN içindeki veritabanını yoksa oluşturur."""

import os
import re
import urllib.parse

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

dsn = os.getenv("MSSQL_DSN")
if not dsn:
    raise SystemExit("MSSQL_DSN missing in .env")

match = re.search(r"DATABASE=([^;]+)", dsn, re.IGNORECASE)
if not match or not re.fullmatch(r"\w+", match.group(1)):
    raise SystemExit("MSSQL_DSN must contain a valid DATABASE name")

db_name = match.group(1)
master_dsn = dsn[:match.start(1)] + "master" + dsn[match.end(1):]
params = urllib.parse.quote_plus(master_dsn)

# CREATE DATABASE bir transaction içinde çalışmaz
engine = create_engine(
    f"mssql+pyodbc:///?odbc_connect={params}",
    isolation_level="AUTOCOMMIT",
)

with engine.connect() as conn:
    conn.execute(text(f"IF DB_ID('{db_name}') IS NULL CREATE DATABASE [{db_name}]"))

print(f"{db_name} veritabanı hazır.")
