"""Load structured F1 data from the Jolpica API into Postgres.

Usage:
    python -m f1rag.ingest.load_structured                # default seasons 2018-2025
    python -m f1rag.ingest.load_structured --start 2023 --end 2024

The loader is idempotent: running it twice gives the same result as running it once.
Every insert is an "upsert" (INSERT ... ON CONFLICT ... DO UPDATE), so existing rows are
updated rather than duplicated. This makes it safe to re-run after a crash or a fix.
"""

import argparse

import psycopg

from f1rag.config import PROJECT_ROOT
from f1rag.db import connect
from f1rag.ingest import jolpica

SCHEMA_FILE = PROJECT_ROOT / "sql" / "schema.sql"


# ---------- Small parsing helpers (the API returns everything as strings) ----------

def to_int(value: str | None) -> int | None:
    return int(value) if value not in (None, "") else None


def lap_time_to_ms(value: str | None) -> int | None:
    """'1:32.608' -> 92608, '58.123' -> 58123, '' or None -> None."""
    if not value:
        return None
    minutes, _, seconds = value.rpartition(":")
    return round((int(minutes or 0) * 60 + float(seconds)) * 1000)


# ---------- Upserts for reference tables ----------

def upsert_circuit(cur: psycopg.Cursor, c: dict) -> None:
    cur.execute(
        """
        INSERT INTO circuits (circuit_id, name, locality, country, lat, lng)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (circuit_id) DO UPDATE SET name = EXCLUDED.name
        """,
        (c["circuitId"], c["circuitName"], c["Location"]["locality"], c["Location"]["country"],
         float(c["Location"]["lat"]), float(c["Location"]["long"])),
    )


def upsert_driver(cur: psycopg.Cursor, d: dict) -> None:
    cur.execute(
        """
        INSERT INTO drivers (driver_id, code, permanent_number, first_name, last_name,
                             date_of_birth, nationality)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (driver_id) DO UPDATE SET code = EXCLUDED.code,
                                              permanent_number = EXCLUDED.permanent_number
        """,
        (d["driverId"], d.get("code"), to_int(d.get("permanentNumber")), d["givenName"],
         d["familyName"], d.get("dateOfBirth"), d.get("nationality")),
    )


def upsert_constructor(cur: psycopg.Cursor, c: dict) -> None:
    cur.execute(
        """
        INSERT INTO constructors (constructor_id, name, nationality)
        VALUES (%s, %s, %s)
        ON CONFLICT (constructor_id) DO UPDATE SET name = EXCLUDED.name
        """,
        (c["constructorId"], c["name"], c.get("nationality")),
    )


def upsert_race(cur: psycopg.Cursor, race: dict) -> int:
    """Insert or update a race and return its race_id."""
    upsert_circuit(cur, race["Circuit"])
    cur.execute(
        """
        INSERT INTO races (season, round, name, circuit_id, race_date)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (season, round) DO UPDATE SET name = EXCLUDED.name,
                                                  race_date = EXCLUDED.race_date
        RETURNING race_id
        """,
        (int(race["season"]), int(race["round"]), race["raceName"],
         race["Circuit"]["circuitId"], race["date"]),
    )
    return cur.fetchone()[0]


# ---------- Per-season loaders ----------

def load_results(cur: psycopg.Cursor, season: int) -> int:
    rows = 0
    for race in jolpica.get_results(season):
        race_id = upsert_race(cur, race)
        for r in race["Results"]:
            upsert_driver(cur, r["Driver"])
            upsert_constructor(cur, r["Constructor"])
            fastest = r.get("FastestLap", {})
            # The API gives retired drivers a position too; we store NULL for anyone not
            # classified (position_text is not a number, e.g. 'R' or 'D').
            position = int(r["positionText"]) if r["positionText"].isdigit() else None
            cur.execute(
                """
                INSERT INTO results (race_id, driver_id, constructor_id, car_number, grid,
                                     position, position_text, points, laps, status,
                                     race_time_ms, fastest_lap_rank, fastest_lap_number,
                                     fastest_lap_time_ms)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (race_id, driver_id) DO UPDATE SET
                    position = EXCLUDED.position, position_text = EXCLUDED.position_text,
                    points = EXCLUDED.points, status = EXCLUDED.status
                """,
                (race_id, r["Driver"]["driverId"], r["Constructor"]["constructorId"],
                 to_int(r.get("number")), to_int(r.get("grid")), position, r["positionText"],
                 float(r["points"]), to_int(r.get("laps")), r.get("status"),
                 to_int(r.get("Time", {}).get("millis")), to_int(fastest.get("rank")),
                 to_int(fastest.get("lap")), lap_time_to_ms(fastest.get("Time", {}).get("time"))),
            )
            rows += 1
    return rows


def load_qualifying(cur: psycopg.Cursor, season: int) -> int:
    rows = 0
    for race in jolpica.get_qualifying(season):
        race_id = upsert_race(cur, race)
        for q in race["QualifyingResults"]:
            upsert_driver(cur, q["Driver"])
            upsert_constructor(cur, q["Constructor"])
            cur.execute(
                """
                INSERT INTO qualifying (race_id, driver_id, constructor_id, position,
                                        q1_time_ms, q2_time_ms, q3_time_ms)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (race_id, driver_id) DO UPDATE SET position = EXCLUDED.position
                """,
                (race_id, q["Driver"]["driverId"], q["Constructor"]["constructorId"],
                 to_int(q.get("position")), lap_time_to_ms(q.get("Q1")),
                 lap_time_to_ms(q.get("Q2")), lap_time_to_ms(q.get("Q3"))),
            )
            rows += 1
    return rows


def load_standings(cur: psycopg.Cursor, season: int) -> int:
    rows = 0
    for s in jolpica.get_driver_standings(season):
        upsert_driver(cur, s["Driver"])
        team = s["Constructors"][-1] if s.get("Constructors") else None  # last team of season
        if team:
            upsert_constructor(cur, team)
        cur.execute(
            """
            INSERT INTO driver_standings (season, driver_id, constructor_id, position, points, wins)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (season, driver_id) DO UPDATE SET position = EXCLUDED.position,
                                                          points = EXCLUDED.points,
                                                          wins = EXCLUDED.wins
            """,
            (season, s["Driver"]["driverId"], team["constructorId"] if team else None,
             to_int(s.get("position")), float(s["points"]), int(s["wins"])),
        )
        rows += 1
    for s in jolpica.get_constructor_standings(season):
        upsert_constructor(cur, s["Constructor"])
        cur.execute(
            """
            INSERT INTO constructor_standings (season, constructor_id, position, points, wins)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (season, constructor_id) DO UPDATE SET position = EXCLUDED.position,
                                                               points = EXCLUDED.points,
                                                               wins = EXCLUDED.wins
            """,
            (season, s["Constructor"]["constructorId"], to_int(s.get("position")),
             float(s["points"]), int(s["wins"])),
        )
        rows += 1
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=int, default=2018)
    parser.add_argument("--end", type=int, default=2025)
    args = parser.parse_args()

    # autocommit: each standalone statement commits immediately, and each
    # `with conn.transaction()` block below is a real, independent transaction.
    with connect(autocommit=True) as conn:
        conn.execute(SCHEMA_FILE.read_text())
        for season in range(args.start, args.end + 1):
            # One transaction per season: if a season fails halfway, none of it is saved.
            with conn.transaction(), conn.cursor() as cur:
                counts = (load_results(cur, season), load_qualifying(cur, season),
                          load_standings(cur, season))
            print(f"{season}: {counts[0]} results, {counts[1]} qualifying, "
                  f"{counts[2]} standings rows")


if __name__ == "__main__":
    main()
