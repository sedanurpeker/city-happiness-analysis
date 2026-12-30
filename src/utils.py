import time
from pathlib import Path

def ensure_dir(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def timestamp_ms():
    return int(time.time() * 1000)
