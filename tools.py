"""Инструменты возвращают данные. Формулировку ответа оставляем модели."""

import json
import os

import requests
from langchain_core.tools import tool
from qdrant_client import models


def make_tools(db, collection, encoder):
    def card(point):
        return {"id": str(point.id), **{
            key: value for key, value in point.payload.items()
            if key != "genre_keys"
        }}

    def match_ids(movie_id):
        return db.retrieve(collection, ids=[movie_id], with_payload=True)

    def search(vector, limit, genre=None, year_from=None, year_to=None,
               min_rating=None, max_duration=None, exclude_ids=None, exclude_genres=None):
        conditions = []
        if genre:
            conditions.append(models.FieldCondition(
                key="genre_keys", match=models.MatchValue(value=genre.strip().casefold())
            ))
        for field, lower, upper in (
            ("year", year_from, year_to), ("rating", min_rating, None),
            ("duration_min", None, max_duration),
        ):
            if lower is not None or upper is not None:
                conditions.append(models.FieldCondition(
                    key=field, range=models.Range(gte=lower, lte=upper)
                ))
        exclusions = [
            models.FieldCondition(
                key="genre_keys", match=models.MatchValue(value=genre.strip().casefold())
            )
            for genre in exclude_genres or []
        ]
        if exclude_ids:
            exclusions.append(models.HasIdCondition(has_id=exclude_ids))
        query_filter = models.Filter(must=conditions, must_not=exclusions)
        points = db.query_points(
            collection, query=vector, query_filter=query_filter,
            limit=max(1, min(limit, 10)), with_payload=True,
        ).points
        return [card(point) for point in points]

    @tool
    def search_content(query: str, genre: str | None = None,
                       year_from: int | None = None, year_to: int | None = None,
                       min_rating: float | None = None, max_duration: int | None = None,
                       exclude_ids: list[str] | None = None,
                       exclude_genres: list[str] | None = None, limit: int = 5) -> list[dict]:
        """Ищи фильмы по русскому или оригинальному названию, сюжету или настроению.

        genre — один жанр как на сайте, годы включительно, рейтинг из каталога,
        max_duration — минуты, exclude_ids — UUID ранее отвергнутых фильмов,
        exclude_genres — жанры, которых пользователь избегает (например, «ужасы»).
        """
        return search(encoder.embed_query(query), limit, genre, year_from,
                      year_to, min_rating, max_duration, exclude_ids, exclude_genres)

    @tool
    def get_details(movie_id: str) -> dict:
        """Верни полную карточку по UUID фильма из результатов поиска."""
        points = match_ids(movie_id)
        return card(points[0]) if points else {"error": "Фильм с таким ID отсутствует."}

    @tool
    def find_similar(movie_id: str, exclude_ids: list[str] | None = None,
                     exclude_genres: list[str] | None = None,
                     limit: int = 5) -> list[dict]:
        """Найди фильмы, близкие по смыслу к указанному UUID, учитывая исключения."""
        points = db.retrieve(collection, ids=[movie_id], with_vectors=True)
        if not points:
            return []
        return search(
            points[0].vector, limit, exclude_ids=[movie_id, *(exclude_ids or [])],
            exclude_genres=exclude_genres,
        )

    @tool
    def web_search(query: str) -> list[dict]:
        """Найди свежие новости, рецензии и отзывы о фильмах через Tavily."""
        key = os.getenv("TAVILY_API_KEY")
        if not key:
            return [{"error": "Для веб-поиска нужен TAVILY_API_KEY."}]
        try:
            response = requests.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {key}"},
                json={"query": query, "max_results": 5}, timeout=25,
            )
            response.raise_for_status()
            results = response.json()["results"]
            return [
                {field: result.get(field, "") for field in ("title", "url", "content")}
                for result in results
            ]
        except (requests.RequestException, KeyError, json.JSONDecodeError):
            return [{"error": "Tavily не вернул результаты. Проверь доступность сервиса и ключ."}]

    return [search_content, get_details, find_similar, web_search]
