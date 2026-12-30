-- Generated from src/models.py
CREATE TABLE [Cities] (
    id INTEGER NOT NULL IDENTITY,
    name VARCHAR(128) NOT NULL,
    PRIMARY KEY (id),
    UNIQUE (name)
);

CREATE TABLE [CityEmotionSummary] (
    id INTEGER NOT NULL IDENTITY,
    city VARCHAR(128) NOT NULL,
    total_faces INTEGER NOT NULL,
    unique_people INTEGER NOT NULL,
    filtered_out INTEGER NOT NULL,
    dominant_counts_json TEXT NULL,
    angry FLOAT NULL,
    disgust FLOAT NULL,
    fear FLOAT NULL,
    happy FLOAT NULL,
    sad FLOAT NULL,
    surprise FLOAT NULL,
    neutral FLOAT NULL,
    run_tag VARCHAR(64) NOT NULL,
    PRIMARY KEY (id)
);

CREATE TABLE [GRAResults] (
    id INTEGER NOT NULL IDENTITY,
    run_tag VARCHAR(100) NOT NULL,
    metric VARCHAR(50) NOT NULL,
    results_json TEXT NOT NULL,
    PRIMARY KEY (id)
);

CREATE TABLE [Videos] (
    id INTEGER NOT NULL IDENTITY,
    city_id INTEGER NOT NULL,
    path VARCHAR(512) NOT NULL,
    annotated_path VARCHAR(512) NULL,
    time_period VARCHAR(50) NULL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(city_id) REFERENCES [Cities] (id)
);

CREATE TABLE [Frames] (
    id INTEGER NOT NULL IDENTITY,
    video_id INTEGER NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp_s FLOAT NOT NULL,
    path VARCHAR(512) NULL,
    PRIMARY KEY (id),
    CONSTRAINT uq_frame_per_video UNIQUE (video_id, frame_index),
    FOREIGN KEY(video_id) REFERENCES [Videos] (id)
);

CREATE TABLE [TimeEmotionSummary] (
    id INTEGER NOT NULL IDENTITY,
    city VARCHAR(128) NOT NULL,
    video_id INTEGER NOT NULL,
    time_period VARCHAR(50) NULL,
    segment_index INTEGER NOT NULL,
    segment_start_s FLOAT NOT NULL,
    segment_end_s FLOAT NOT NULL,
    total_faces INTEGER NOT NULL,
    happy FLOAT NULL,
    sad FLOAT NULL,
    angry FLOAT NULL,
    fear FLOAT NULL,
    disgust FLOAT NULL,
    surprise FLOAT NULL,
    neutral FLOAT NULL,
    run_tag VARCHAR(64) NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(video_id) REFERENCES [Videos] (id)
);

CREATE TABLE [Faces] (
    id INTEGER NOT NULL IDENTITY,
    frame_id INTEGER NOT NULL,
    x INTEGER NULL,
    y INTEGER NULL,
    w INTEGER NULL,
    h INTEGER NULL,
    person_id INTEGER NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(frame_id) REFERENCES [Frames] (id)
);

CREATE INDEX [ix_Faces_person_id] ON [Faces] (person_id);

CREATE TABLE [Emotions] (
    id INTEGER NOT NULL IDENTITY,
    face_id INTEGER NOT NULL,
    label VARCHAR(32) NOT NULL,
    score FLOAT NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(face_id) REFERENCES [Faces] (id)
);
