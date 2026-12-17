"""Data layer for the Karachi Housing Finder: cleaning, SQLite queries and home matching.

Nothing in this file imports Streamlit, so every function can be tested with plain pytest.
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

# Every known spelling of a neighborhood (trimmed and lowercased) -> its official name in areas.csv
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

LISTING_COLS = [
    "listing_id",
    "title",
    "area_id",
    "area_name",
    "bedrooms",
    "baths",
    "sqft",
    "price_crore",
    "year_built",
]

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]

PKR_PER_CRORE = 10_000_000


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """Clean the raw listings, then save them to SQLite with a quality report.

    Returns (clean listings, report). The input DataFrames are never modified, and running it
    again gives the same result because both tables are replaced rather than appended to.
    """
    report = {"raw_listings": len(raw_listings_df)}

    # 1. Remove repeated listings
    clean = raw_listings_df.drop_duplicates(subset=["listing_id"]).copy()
    report["duplicates_removed"] = report["raw_listings"] - len(clean)

    # 2. Standardize neighborhood names, then look up their area_id
    clean["area_name"] = clean["area_raw"].str.strip().str.lower().map(AREA_MAP)
    area_ids = dict(zip(areas_df["area_name"], areas_df["area_id"]))
    clean["area_id"] = clean["area_name"].map(area_ids)

    # A spelling missing from AREA_MAP would get no area_id and later vanish from the INNER JOIN,
    # so stop here and say which spelling needs adding.
    unknown_areas = clean.loc[clean["area_id"].isna(), "area_raw"].unique().tolist()
    if unknown_areas:
        raise ValueError(f"Unknown neighborhood names, add them to AREA_MAP: {unknown_areas}")

    # 3. Drop impossible prices first, so they cannot distort the quartiles below
    has_valid_price = clean["price_crore"] > 0
    report["negative_prices_dropped"] = int((~has_valid_price).sum())
    clean = clean[has_valid_price]

    # 4. Drop extreme prices above Q3 + 1.5 * IQR
    q1 = clean["price_crore"].quantile(0.25)
    q3 = clean["price_crore"].quantile(0.75)
    upper_limit = q3 + 1.5 * (q3 - q1)
    is_outlier = clean["price_crore"] > upper_limit
    report["price_upper_limit_crore"] = round(float(upper_limit), 2)
    report["outlier_prices_dropped"] = int(is_outlier.sum())
    clean = clean[~is_outlier]

    # 5. A blank year_built is fine (it is optional), so those rows stay in.
    #    Int64 allows blanks and keeps years as 2021 instead of 2021.0.
    clean["year_built"] = clean["year_built"].astype("Int64")
    report["missing_year_built_kept"] = int(clean["year_built"].isna().sum())
    report["clean_listings"] = len(clean)

    clean = clean[LISTING_COLS].reset_index(drop=True)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        areas_df.to_sql("areas", conn, if_exists="replace", index=False)
        clean.to_sql("listings", conn, if_exists="replace", index=False)

    report_path = db_path.parent / "quality_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return clean, report


def _read_sql(db_path: Path, sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run one SELECT and close the connection (sqlite3's own `with` only commits)."""
    with closing(sqlite3.connect(db_path)) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Return every clean listing together with its neighborhood's zone."""
    sql = """
        SELECT l.listing_id, l.title, a.area_name, a.zone,
               l.bedrooms, l.baths, l.sqft, l.price_crore, l.year_built
        FROM listings l
        INNER JOIN areas a ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC;
    """
    listings = _read_sql(db_path, sql)
    listings["year_built"] = listings["year_built"].astype("Int64")
    return listings


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
    """Return average price and size for each neighborhood with at least `min_listings` homes."""
    sql = """
        SELECT a.area_name, a.zone,
               COUNT(l.listing_id) AS listing_count,
               ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
               ROUND(AVG(l.sqft), 0) AS avg_sqft
        FROM listings l
        INNER JOIN areas a ON l.area_id = a.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC;
    """
    return _read_sql(db_path, sql, params=(min_listings,))


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Return neighborhoods that have no listings at all.

    LEFT JOIN keeps every area. Where no listing matched, the listing columns are NULL.
    """
    sql = """
        SELECT a.area_id, a.area_name, a.zone
        FROM areas a
        LEFT JOIN listings l ON a.area_id = l.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name;
    """
    return _read_sql(db_path, sql)


def add_price_per_sqft(listings_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with price_per_sqft in PKR, so homes of different sizes can be compared."""
    with_rate = listings_df.copy()
    price_pkr = with_rate["price_crore"] * PKR_PER_CRORE
    with_rate["price_per_sqft"] = (price_pkr / with_rate["sqft"]).round(0).astype(int)
    return with_rate


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return the `top_n` homes closest to the buyer's target, with a 0-100 match_pct column.

    Each feature is min-max scaled to 0..1 first. Without that, sqft (in the thousands) would
    decide every match and bedrooms (2 to 5) would hardly count.
    """
    features = listings_df[MATCH_FEATURE_COLS].to_numpy(dtype=np.float64)
    target = np.array([target_bedrooms, target_sqft, target_price_crore], dtype=np.float64)

    # Scale the target with the homes' own min and span, so both are measured on the same ruler
    col_min = features.min(axis=0)
    span = features.max(axis=0) - col_min
    safe_span = np.where(span == 0, 1.0, span)  # avoid 0/0 when every home has the same value
    scaled_homes = (features - col_min) / safe_span
    scaled_target = (target - col_min) / safe_span

    distances = np.linalg.norm(scaled_homes - scaled_target, axis=1)

    # sqrt(3) is the longest possible distance inside a 1x1x1 cube, so it maps to a 0% match.
    # A target outside the range of the data can be further away than that, hence the clip.
    max_distance = np.sqrt(len(MATCH_FEATURE_COLS))
    match_pct = np.clip(1 - distances / max_distance, 0, 1) * 100

    ranked = listings_df.copy()
    ranked["match_pct"] = match_pct.round(1)
    closest_first = np.argsort(distances, kind="stable")
    return ranked.iloc[closest_first].head(top_n).reset_index(drop=True)
