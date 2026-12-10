"""Превращает карточки из CSV в документы для поиска по смыслу."""

import csv
import os
from contextlib import closing
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient, models

DATA = Path(__file__).resolve().parent / "data"
BATCH_SIZE = 64


def embeddings():
    return OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )


def collection_name(encoder):
    # Вектор запроса должен быть получен той же моделью, что и вектор фильма.
    return f"movies_{encoder.model}"


def movie_text(movie):
    return "\n".join(
        f"{label}: {movie[field]}"
        for field, label in (
            ("title", "Название"), ("original_title", "Оригинальное название"),
            ("genres", "Жанры"), ("director", "Режиссёр"),
            ("cast", "Актёры"), ("country", "Страна"), ("description", "Сюжет"),
        )
        if movie[field]
    )


def movie_payload(movie):
    payload = dict(movie)
    for field in ("year", "duration_min", "num_ratings"):
        payload[field] = int(movie[field]) if movie[field] else None
    payload["rating"] = float(movie["rating"]) if movie["rating"] else None
    payload["genre_keys"] = [
        genre.strip().casefold() for genre in movie["genres"].split("|") if genre.strip()
    ]
    return payload


def build_index():
    load_dotenv()
    with (DATA / "raw.csv").open(encoding="utf-8-sig", newline="") as file:
        movies = list(csv.DictReader(file))
    if not movies:
        raise ValueError("В data/raw.csv нет карточек. Сначала запусти parser.py.")

    encoder = embeddings()
    collection = collection_name(encoder)
    with closing(QdrantClient(path=str(DATA / "db"))) as db:
        for start in range(0, len(movies), BATCH_SIZE):
            batch = movies[start:start + BATCH_SIZE]
            vectors = encoder.embed_documents([movie_text(movie) for movie in batch])
            if not db.collection_exists(collection):
                db.create_collection(
                    collection, vectors_config=models.VectorParams(
                        size=len(vectors[0]), distance=models.Distance.COSINE
                    )
                )
            points = [
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, movie["url"])),
                    vector=vector, payload=movie_payload(movie),
                )
                for movie, vector in zip(batch, vectors, strict=True)
            ]
            db.upsert(collection, points)
            print(f"Проиндексировано {start + len(batch)} из {len(movies)}")


if __name__ == "__main__":
    build_index()
