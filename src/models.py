"""
models.py — SQLAlchemy ORM modelleri

Değişiklikler (önceki sürüme göre):
- CityEmotionSummary: filtered_out ve dominant_counts_json alanları eklendi
  filtered_out: Geçersiz yüz tespiti sayısı (boyut/oran/güven filtresi)
  dominant_counts_json: Kişi bazlı baskın duygu dağılımı {"happy": 4, "sad": 2, ...}
"""

from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, UniqueConstraint, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from .db import Base


class City(Base):
    __tablename__ = "Cities"

    id = Column(Integer, primary_key=True)
    name = Column(String(128), unique=True, nullable=False)

    videos = relationship("Video", back_populates="city")


class Video(Base):
    __tablename__ = "Videos"

    id = Column(Integer, primary_key=True)
    city_id = Column(Integer, ForeignKey("Cities.id"), nullable=False)
    path = Column(String(512), nullable=False)
    annotated_path = Column(String(512), nullable=True)
    time_period = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    city = relationship("City", back_populates="videos")
    frames = relationship("Frame", back_populates="video")


class Frame(Base):
    __tablename__ = "Frames"

    id = Column(Integer, primary_key=True)
    video_id = Column(Integer, ForeignKey("Videos.id"), nullable=False)
    frame_index = Column(Integer, nullable=False)
    timestamp_s = Column(Float, nullable=False)
    path = Column(String(512), nullable=True)

    video = relationship("Video", back_populates="frames")
    faces = relationship("Face", back_populates="frame")

    __table_args__ = (
        UniqueConstraint("video_id", "frame_index", name="uq_frame_per_video"),
    )


class Face(Base):
    __tablename__ = "Faces"

    id = Column(Integer, primary_key=True)
    frame_id = Column(Integer, ForeignKey("Frames.id"), nullable=False)
    x = Column(Integer)
    y = Column(Integer)
    w = Column(Integer)
    h = Column(Integer)
    person_id = Column(Integer, nullable=True, index=True)

    frame = relationship("Frame", back_populates="faces")
    emotions = relationship("Emotion", back_populates="face")


class Emotion(Base):
    __tablename__ = "Emotions"

    id = Column(Integer, primary_key=True)
    face_id = Column(Integer, ForeignKey("Faces.id"), nullable=False)
    label = Column(String(32), nullable=False)
    score = Column(Float, nullable=False)

    face = relationship("Face", back_populates="emotions")


class CityEmotionSummary(Base):
    __tablename__ = "CityEmotionSummary"

    id = Column(Integer, primary_key=True)
    city = Column(String(128), nullable=False)

    # total_faces artık "benzersiz kişi sayısı" anlamına geliyor
    # unique_people ile eş değer — ikisi de korundu geriye dönük uyum için
    total_faces = Column(Integer, nullable=False)
    unique_people = Column(Integer, nullable=False, default=0)

    # Elenen geçersiz tespit sayısı (heykel, poster, ekran vs.)
    filtered_out = Column(Integer, nullable=False, default=0)

    # Kişi bazlı baskın duygu dağılımı JSON olarak saklanıyor
    # Örnek: '{"happy": 4, "sad": 2, "neutral": 3}'
    dominant_counts_json = Column(Text, nullable=True)

    # Duygu skorları: kişi başına ortalama, normalize edilmiş
    angry = Column(Float, default=0.0)
    disgust = Column(Float, default=0.0)
    fear = Column(Float, default=0.0)
    happy = Column(Float, default=0.0)
    sad = Column(Float, default=0.0)
    surprise = Column(Float, default=0.0)
    neutral = Column(Float, default=0.0)

    run_tag = Column(String(64), nullable=False)


class TimeEmotionSummary(Base):
    __tablename__ = "TimeEmotionSummary"

    id = Column(Integer, primary_key=True)
    city = Column(String(128), nullable=False)
    video_id = Column(Integer, ForeignKey("Videos.id"), nullable=False)
    time_period = Column(String(50), nullable=True)

    segment_index = Column(Integer, nullable=False)
    segment_start_s = Column(Float, nullable=False)
    segment_end_s = Column(Float, nullable=False)
    total_faces = Column(Integer, nullable=False)

    happy = Column(Float, default=0.0)
    sad = Column(Float, default=0.0)
    angry = Column(Float, default=0.0)
    fear = Column(Float, default=0.0)
    disgust = Column(Float, default=0.0)
    surprise = Column(Float, default=0.0)
    neutral = Column(Float, default=0.0)

    run_tag = Column(String(64), nullable=False)


class GRAResults(Base):
    __tablename__ = "GRAResults"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_tag = Column(String(100), nullable=False)
    metric = Column(String(50), nullable=False)
    results_json = Column(Text, nullable=False)
