"""Data loader for the conflict / disaster / peace night-time-lights (NTL) dataset.

Usage:
    from data_loader import load_data

    cases, ntl_data = load_data()
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

COUNTRIES_URL = (
    r"https://raw.githubusercontent.com/oderofrancis/rona/main/Countries-Continents.csv"
)

# Countries missing from (or named differently in) the continent lookup table.
MISSING_COUNTRIES = {
    "Continent": [
        "Africa", "Africa", "Asia", "Asia", "North America", "Asia",
        "North America", "Africa", "Asia", "North America", "Oceania",
        "North America", "North America", "North America", "South America",
        "Africa", "Europe", "Africa", "Africa", "Europe", "Africa", "Asia",
        "Asia", "Asia", "Asia", "Asia", "Oceania",
    ],
    "Country": [
        "DR Congo", "Mayotte", "Myanmar", "Myanmar (post-coup)", "México",
        "Palestine (Israel)", "Puerto Rico", "Réunion", "Taiwan",
        "United States", "French Polynesia", "Aruba", "Curaçao", "Martinique",
        "French Guiana", "Western Sahara", "Jersey", "São Tomé and Príncipe",
        "Republic of the Congo", "Kosovo",
        "Swaziland",  # now officially Eswatini
        "Northern Cyprus", "Palestine", "North Korea", "South Korea",
        "Timor-Leste", "New Caledonia",
    ],
}

DISASTER_TYPES = ["earthquake", "cyclone", "flood"]
CASE_DATE_COLS = ["event_date", "event_start", "event_end", "window_start", "window_end"]
CASE_DROP_COLS = [
    "source_cluster_id", "catalog_event_date", "catalog_event_dates",
    "shift_reason", "window_anchor", "notes", "raster_path",
]


def _is_consecutive(s: pd.Series) -> bool:
    """True if the dates are unique and every gap is exactly 1 day."""
    s = s.sort_values()
    return s.is_unique and (s.diff().dropna() == pd.Timedelta(days=1)).all()


def load_country_continents(url: str = COUNTRIES_URL) -> pd.DataFrame:
    """Country -> Continent lookup, patched with MISSING_COUNTRIES."""
    data_countries = pd.read_csv(url)
    data_countries = pd.concat(
        [data_countries, pd.DataFrame(MISSING_COUNTRIES)], ignore_index=True
    )
    return data_countries.rename(columns={"Country": "country"})


def load_event_cases(data_dir: str | Path, data_countries: pd.DataFrame):
    """Load the conflict/disaster cases and their NTL time series."""
    data_dir = Path(data_dir)

    ntl_data = pd.read_csv(data_dir / "ntl_cases.csv")[["case_id", "time", "ntl_filled", "ntl"]]
    ntl_data["time"] = pd.to_datetime(ntl_data["time"])
    ntl_data = ntl_data.sort_values(["case_id", "time"]).reset_index(drop=True)
    ntl_data["time_step"] = ntl_data.groupby("case_id").cumcount()

    cases = pd.read_csv(data_dir / "cases.csv").drop(columns=CASE_DROP_COLS)
    for col in CASE_DATE_COLS:
        cases[col] = pd.to_datetime(cases[col])

    cases = cases.merge(
        data_countries[["country", "Continent"]], on="country", how="left"
    ).set_index("case_id")

    return cases, ntl_data


def load_peaceful_cities(
    data_dir: str | Path,
    data_countries: pd.DataFrame,
    n_cities: int,
    min_days: int = 60,
    random_state: int = 42,
):
    """Load peaceful cities, clean them, sample `n_cities` (stratified by
    continent) and draw a random pseudo-event date for each.

    Returns (peaceful_cities, ntl_peaceful_cities).
    """
    data_dir = Path(data_dir)

    ntl_cities = pd.read_csv(data_dir / "ntl_cities.csv",
    usecols=lambda c: c not in { "ntl_valid_frac", "ntl_missing"},)
    ntl_cities["time"] = pd.to_datetime(ntl_cities["time"])
    ntl_cities = ntl_cities.rename(columns={"city_id": "case_id"})

    ntl_cities = ntl_cities.sort_values(["case_id", "time"])

    valid = ntl_cities.groupby("case_id")["time"].apply(_is_consecutive)
    ntl_cities = ntl_cities[ntl_cities["case_id"].isin(valid[valid].index)]

    ntl_cities["time_step"] = ntl_cities.groupby("case_id").cumcount()
    n_days = ntl_cities.groupby("case_id")["time_step"].transform("size")
    ntl_cities = ntl_cities[n_days >= min_days]
    # Keep only data that have less than half of their values missing
    counts = ntl_cities.groupby("case_id")["ntl"].count()
    valid_ids = counts.index[counts > 1096 / 2]
    ntl_cities = ntl_cities[ntl_cities["case_id"].isin(valid_ids)]

    cases_cities = gpd.read_file(data_dir / "cities.geojson")[["city_id", "city", "country"]]
    cases_cities = cases_cities.rename(columns={"city_id": "case_id"})
    cases_cities = cases_cities[cases_cities["case_id"].isin(ntl_cities["case_id"].unique())]
    cases_cities["event_type"] = "peace"
    cases_cities.loc[
        cases_cities["country"] == "Democratic Republic of the Congo", "country"
    ] = "DR Congo"
    cases_cities.loc[cases_cities["country"] == "Côte d'Ivoire", "country"] = "Cote d'Ivoire"

    cases_cities = cases_cities.merge(
        data_countries[["country", "Continent"]], on="country", how="left"
    )

    # Randomly select cities (stratified by continent)
    peaceful_cities, _ = train_test_split(
        cases_cities,
        train_size=n_cities,
        stratify=cases_cities["Continent"],
        random_state=random_state,
    )
    ntl_peaceful = ntl_cities[ntl_cities["case_id"].isin(peaceful_cities["case_id"].unique())]

    # Randomly select an event date in each peaceful city
    random_dates = {}
    for case_id, grp in ntl_peaceful.groupby("case_id"):
        start, end = grp["time"].min(), grp["time"].max()
        lower = start + pd.DateOffset(months=1)  # > 1 month after the start
        upper = end - pd.Timedelta(days=30)      # >= 30 days before the end
        candidates = grp.loc[(grp["time"] > lower) & (grp["time"] <= upper), "time"]
        if candidates.empty:                     # city too short for this window
            continue
        random_dates[case_id] = candidates.iloc[
            np.random.default_rng(random_state).integers(len(candidates))
        ]

    peaceful_cities["n_events"] = 1
    event = peaceful_cities["case_id"].map(random_dates)
    peaceful_cities[["event_date", "event_start", "event_end", "event_dates"]] = pd.concat(
        [event] * 4, axis=1
    ).values
    peaceful_cities["window_start"] = peaceful_cities["case_id"].map(
        ntl_peaceful.groupby("case_id")["time"].min()
    )
    peaceful_cities["window_end"] = peaceful_cities["case_id"].map(
        ntl_peaceful.groupby("case_id")["time"].max()
    )

    return peaceful_cities, ntl_peaceful


def load_data(
    events_dir: str | Path = "final_pre365",
    peaceful_dir: str | Path = "peaceful_cities",
    countries_url: str = COUNTRIES_URL,
    min_city_days: int = 60,
    random_state: int = 42,
):
    """Load and merge event cases and peaceful cities.

    Returns
    -------
    cases : DataFrame indexed by case_id (event_type is one of
            'disaster', 'conflict', 'peace')
    ntl_data : long-format NTL time series for all cases
    """
    data_countries = load_country_continents(countries_url)
    cases, ntl_data = load_event_cases(events_dir, data_countries)

    n_conflict = int((cases["event_type"] == "conflict").sum())
    peaceful_cities, ntl_peaceful = load_peaceful_cities(
        peaceful_dir, data_countries, n_cities=n_conflict,
        min_days=min_city_days, random_state=random_state,
    )

    cases = pd.concat([cases, peaceful_cities.set_index("case_id")], ignore_index=False)
    ntl_data = pd.concat([ntl_data, ntl_peaceful], ignore_index=True)

    cases["event_type"] = cases["event_type"].apply(
        lambda x: "disaster" if x in DISASTER_TYPES else x
    )
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    folds = [te for _, te in sgkf.split(cases, cases['event_type'], cases['city'])]
    case_split = pd.Series('train', index=cases.index)
    case_split.iloc[folds[0]] = 'test'
    case_split.iloc[folds[1]] = 'val'

    cases['split_event_type'] = cases.index.map(case_split)
    ntl_data = ntl_data.merge(
            cases[['split_event_type']].reset_index(inplace=False),

            on='case_id',
            how='left')
    
    
    folds = [te for _, te in sgkf.split(cases, cases['Continent'], cases['city'])]
    case_split = pd.Series('train', index=cases.index)
    case_split.iloc[folds[0]] = 'test'
    case_split.iloc[folds[1]] = 'val'

    cases['split_Continent'] = cases.index.map(case_split)
    ntl_data = ntl_data.merge(
                cases[['split_Continent']].reset_index(inplace=False),
    
                on='case_id',
                how='left')
    return cases, ntl_data


if __name__ == "__main__":
    cases, ntl_data = load_data()
    print(cases["event_type"].value_counts())
    print(ntl_data.shape)