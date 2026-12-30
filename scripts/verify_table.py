import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
from src.db import get_session
from src.models import GRAResults

with next(get_session()) as db:
    row = db.query(GRAResults).filter(
        GRAResults.metric == "happiness_city"
    ).order_by(GRAResults.id.desc()).first()

    ranking = json.loads(row.results_json)["ranking"]

    print(f"{'Sehir':<12}{'Kisi':>6}{'Mutlu':>8}{'Uzgun':>8}{'Ofke':>8}{'Korku':>8}{'Notr':>8}{'GRA':>8}")
    toplam = 0
    for r in ranking:
        n = int(r.get('unique_people', 0))
        toplam += n
        print(f"{r['city']:<12}{n:>6}"
              f"{r.get('happy',0)*100:>8.1f}{r.get('sad',0)*100:>8.1f}"
              f"{r.get('angry',0)*100:>8.1f}{r.get('fear',0)*100:>8.1f}"
              f"{r.get('neutral',0)*100:>8.1f}{r.get('final_score',0):>8.3f}")
    print("Toplam kisi:", toplam)
