from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
import urllib.parse, os
from dotenv import load_dotenv

load_dotenv()
database_url = os.getenv("DATABASE_URL")
dsn = os.getenv("MSSQL_DSN")

if not database_url:
    if not dsn:
        raise RuntimeError("Set MSSQL_DSN or DATABASE_URL in .env")
    database_url = f"mssql+pyodbc:///?odbc_connect={urllib.parse.quote_plus(dsn)}"

engine = create_engine(database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

def get_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
