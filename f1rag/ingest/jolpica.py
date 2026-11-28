"""Small client for the Jolpica F1 API (an Ergast-compatible, free, no-key API).

Docs: https://github.com/jolpica/jolpica-f1/blob/main/docs/README.md

Three things this module handles so the rest of the code doesn't have to:
  1. Pagination: the API returns at most 100 rows per request, so we loop over pages.
  2. Rate limits: Jolpica allows roughly 4 requests/second and 500/hour, so we pause
     between requests and back off if we get HTTP 429 (Too Many Requests).
  3. Caching: every response is saved to data/raw/ as JSON. Re-running ingestion reads
     from disk instead of calling the API again (faster, and kinder to the free service).
"""

import json
import time

import requests

from f1rag.config import DATA_DIR

BASE_URL = "https://api.jolpi.ca/ergast/f1"
PAGE_SIZE = 100            # maximum the API allows
SECONDS_BETWEEN_CALLS = 0.5
CACHE_DIR = DATA_DIR / "raw" / "jolpica"


def _get_json(path: str, offset: int) -> dict:
    """Fetch one page, from the disk cache if we already have it."""
    cache_file = CACHE_DIR / f"{path.replace('/', '_')}_offset{offset}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    url = f"{BASE_URL}/{path}.json"
    for attempt in range(5):
        response = requests.get(url, params={"limit": PAGE_SIZE, "offset": offset}, timeout=30)
        if response.status_code == 429:          # rate limited: wait longer each time
            time.sleep(2 ** attempt * 5)
            continue
        response.raise_for_status()
        break
    else:
        raise RuntimeError(f"Still rate limited after 5 attempts: {url}")

    time.sleep(SECONDS_BETWEEN_CALLS)
    data = response.json()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data))
    return data


def _get_all_pages(path: str) -> list[dict]:
    """Return the MRData block of every page for an endpoint."""
    pages, offset = [], 0
    while True:
        mr_data = _get_json(path, offset)["MRData"]
        pages.append(mr_data)
        offset += PAGE_SIZE
        if offset >= int(mr_data["total"]):
            return pages


def _get_races(path: str, rows_key: str) -> list[dict]:
    """Fetch race-level data (results, qualifying, ...) for a whole season.

    Pagination counts *rows* (e.g. individual driver results), not races, so one race's
    results can be split across two pages. We merge them back together by round number.
    """
    races_by_round: dict[str, dict] = {}
    for page in _get_all_pages(path):
        for race in page["RaceTable"]["Races"]:
            if race["round"] in races_by_round:
                existing = races_by_round[race["round"]]
                existing.setdefault(rows_key, []).extend(race.get(rows_key, []))
            else:
                races_by_round[race["round"]] = race
    return sorted(races_by_round.values(), key=lambda r: int(r["round"]))


# ---------- Public functions: one per kind of data ----------

def get_schedule(season: int) -> list[dict]:
    """All races in a season (name, date, circuit)."""
    return _get_races(f"{season}", rows_key="_none")


def get_results(season: int) -> list[dict]:
    """Every race in the season, each with a 'Results' list (one entry per driver)."""
    return _get_races(f"{season}/results", rows_key="Results")


def get_qualifying(season: int) -> list[dict]:
    """Every race in the season, each with a 'QualifyingResults' list."""
    return _get_races(f"{season}/qualifying", rows_key="QualifyingResults")


def get_driver_standings(season: int) -> list[dict]:
    """Final drivers' championship standings for the season."""
    lists = _get_all_pages(f"{season}/driverstandings")[0]["StandingsTable"]["StandingsLists"]
    return lists[0]["DriverStandings"] if lists else []


def get_constructor_standings(season: int) -> list[dict]:
    """Final constructors' championship standings for the season."""
    lists = _get_all_pages(f"{season}/constructorstandings")[0]["StandingsTable"]["StandingsLists"]
    return lists[0]["ConstructorStandings"] if lists else []
