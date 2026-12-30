"""Veritabanı tablolarını oluşturur."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import models  # noqa: F401  tabloları Base'e kaydeder
from src.db import Base, engine

if __name__ == "__main__":
    Base.metadata.create_all(bind=engine)
    print("Tablolar oluşturuldu.")
