# City Happiness Analysis

[![CI](https://github.com/sedanurpeker/city-happiness-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/sedanurpeker/city-happiness-analysis/actions/workflows/ci.yml)

My computer engineering graduation project. It estimates facial emotions in city videos, tracks people across frames and ranks 21 Turkish cities with Grey Relational Analysis (GRA).

**[Live demo](https://sedanurpeker.github.io/city-happiness-analysis/)** (static version with the exported results, in Turkish)

![Dashboard with city count, top score and map](docs/screenshot.jpg)

## Results

- 63 videos from 21 cities: morning, afternoon and evening for each city
- 2,909 tracked people passed the quality filters
- Highest scores: Hatay (0.750), Antalya (0.732), Konya (0.661)

These scores describe the people visible in the selected videos. They do not measure how happy a city is.

## How it works

1. **Detection:** RetinaFace finds faces in sampled frames.
2. **Filtering:** small, blurred, masked and poster-like faces are excluded.
3. **Tracking:** a custom tracker combines position, overlap and FaceNet512 embeddings to reduce double counting within a video.
4. **Emotion analysis:** DeepFace scores seven emotions, combined over several frames per person.
5. **Ranking:** GRA combines the city averages, with a reliability factor for small samples.

Faces are pixelated in the annotated city videos. Source videos and per-person outputs are not included in this repository.

## Tech stack

- **Computer vision:** Python, OpenCV, DeepFace, TensorFlow, HSEmotion (webcam mode)
- **Backend and data:** Flask, SQLAlchemy, SQL Server or SQLite, pandas, NumPy
- **Dashboard:** Bootstrap, Chart.js, Plotly, Leaflet

## Run locally

Requires Python 3.12. The commands are for Windows Command Prompt.

```bash
git clone https://github.com/sedanurpeker/city-happiness-analysis.git
cd city-happiness-analysis
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Set `MSSQL_DSN` in `.env`, then create the database and start the app:

```bash
python scripts/create_db.py
python scripts/init_db.py
python src/web_portal/app.py
```

Open `http://localhost:5000`. A new database is empty, so the ranking appears after a city video has been analysed.

To use SQLite, set `DATABASE_URL` in `.env` and skip `create_db.py`.

## Tests

```bash
pip install pytest
python -m pytest
```

The tests cover the GRA calculation and check that the published ranking can be reproduced from the exported emotion averages.

## Limitations

- There is no manually labelled ground truth, so classification accuracy was not measured.
- Three videos per city are not a representative sample.
- Negative emotions need higher confidence than positive ones to be counted, which can shift scores upwards.
- Lighting, camera angle and distance affect the predictions.
- The app is intended for local use and has no authentication.

## Academic context

Graduation project by Sedanur Peker, supervised by Assoc. Prof. Dr. Selman Hızal, at Sakarya University of Applied Sciences, Computer Engineering, 2025–2026.
