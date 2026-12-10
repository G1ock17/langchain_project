"""Собирает карточки Film.ru и сохраняет каждую успешную запись в CSV."""

import argparse
import csv
import datetime
import json
import logging
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.film.ru"
RAW_CSV = Path(__file__).resolve().parent / "data" / "raw.csv"
FIELDS = [
    "title", "original_title", "year", "genres", "director", "cast", "country",
    "rating", "num_ratings", "duration_min", "description", "poster_url", "url",
]


def fetch_html(session, url, delay):
    # Пауза действует и после ошибок, чтобы следующая страница не ушла сразу.
    try:
        response = session.get(url, timeout=15)
        response.raise_for_status()
        return BeautifulSoup(response.content, "html.parser", from_encoding="utf-8")
    finally:
        time.sleep(delay)


def catalog_links(soup):
    links = {}
    for anchor in soup.select(".redesign_afisha_movie a[href]"):
        path = urlsplit(anchor["href"]).path
        if re.fullmatch(r"/movies/[^/]+", path):
            links[urljoin(BASE_URL, path)] = None
    return list(links)


def values(items, separator=", "):
    """JSON-LD может хранить одно значение или список значений."""
    if not isinstance(items, list):
        items = [items] if items else []
    strings = [item.get("name", "") if isinstance(item, dict) else str(item) for item in items]
    return separator.join(value.strip() for value in strings if value.strip())


def parse_movie(soup, url):
    # JSON-LD — структурированные данные внутри HTML, подготовленные самим сайтом.
    movie = None
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(script.get_text())
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data.get("@type") == "Movie":
            movie = data
            break
    if not movie or not movie.get("name"):
        raise ValueError("В HTML нет карточки Movie с названием")

    year = re.match(r"\d{4}", str(movie.get("dateCreated") or movie.get("datePublished", "")))
    runtime = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?", movie.get("duration") or "")
    minutes = int(runtime[1] or 0) * 60 + int(runtime[2] or 0) if runtime else None
    ratings = movie.get("aggregateRating") or {}
    poster = soup.select_one(".wrapper_movies_poster[data-src], meta[property='og:image']")
    poster_path = (poster.get("data-src") or poster.get("content") or "") if poster else ""
    return {
        "title": movie["name"],
        "original_title": movie.get("alternateName"),
        "year": year[0] if year else None,
        "genres": values(movie.get("genre"), " | "),
        "director": values(movie.get("director")),
        "cast": values(movie.get("actor")),
        "country": values(movie.get("countryOfOrigin")),
        "rating": ratings.get("ratingValue"),
        "num_ratings": ratings.get("ratingCount"),
        "duration_min": minutes,
        "description": movie.get("description"),
        "poster_url": urljoin(BASE_URL, poster_path) if poster_path else "",
        "url": url,
    }


def collect_movies(target, delay):
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    saved = set()
    if RAW_CSV.exists() and RAW_CSV.stat().st_size:
        with RAW_CSV.open(encoding="utf-8-sig", newline="") as file:
            saved = {row["url"] for row in csv.DictReader(file) if row["url"]}
    if len(saved) >= target:
        return len(saved)

    with requests.Session() as session, RAW_CSV.open("a", encoding="utf-8-sig", newline="") as file:
        session.headers["User-Agent"] = "FindMyMovieStudentProject/1.0"
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if file.tell() == 0:
            writer.writeheader()

        # Берём популярные фильмы разных лет. Прошедшие годы дают больше
        # заполненных карточек и не требуют эмулировать кнопку «Показать ещё».
        for year in range(datetime.date.today().year - 1, 1894, -1):
            catalog = f"{BASE_URL}/a-z/movies/view/{year}"
            try:
                links = catalog_links(fetch_html(session, catalog, delay))
            except requests.RequestException as error:
                logging.warning("Каталог %s: %s", catalog, error)
                if should_stop(error):
                    break
                continue
            logging.info("Каталог %d: %d ссылок, в CSV %d фильмов", year, len(links), len(saved))
            for url in links:
                if url in saved:
                    continue
                try:
                    movie = parse_movie(fetch_html(session, url, delay), url)
                except (requests.RequestException, ValueError, TypeError, AttributeError) as error:
                    logging.warning("Карточка %s: %s", url, error)
                    if isinstance(error, requests.RequestException) and should_stop(error):
                        return len(saved)
                    continue
                writer.writerow(movie)
                file.flush()
                saved.add(url)
                if len(saved) >= target:
                    return len(saved)
    return len(saved)


def should_stop(error):
    # Ограничение сайта или отсутствие сети — повод завершить этот запуск.
    response = error.response
    return isinstance(error, requests.ConnectionError) or (
        response is not None and response.status_code in (403, 429)
    )


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--target", type=int, default=500, help="Всего фильмов в CSV")
    arguments.add_argument("--delay", type=float, default=1.0, help="Пауза между запросами")
    args = arguments.parse_args()
    if args.target < 1 or args.delay < 1:
        arguments.error("Нужно указать target >= 1 и delay >= 1 секунды.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        count = collect_movies(args.target, args.delay)
    except KeyboardInterrupt:
        print(f"Сбор прерван. Прогресс сохранён в {RAW_CSV}.")
        return 130
    print(f"Собрано {count} из {args.target}. Файл {RAW_CSV}")
    return 0 if count >= args.target else 1


if __name__ == "__main__":
    raise SystemExit(main())
