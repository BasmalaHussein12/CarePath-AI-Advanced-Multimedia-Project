
"""Build the lifestyle features dataset for CarePath-AI."""

from pathlib import Path
import re
import pandas as pd


# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"
OUTPUT_DIR = DATA_DIR / "processed"
OUTPUT_FILE = OUTPUT_DIR / "lifestyle_features.csv"

# Missing values used in the original dataset
MISSING_VALUES = ["NA", "", r"\N"]

# We use Visit 2 for the first version
VISIT_NUMBER = 2

# Final feature names and order
FEATURES = [
    "sleep_hours",
    "activity_met_min_week",
    "stress_score"
]


def normalize_name(name):
    """Normalize column/file names to simplify matching."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_csv_by_tokens(tokens):
    """Find a questionnaire CSV inside the Data folder."""

    candidates = []

    for path in DATA_DIR.rglob("*.csv"):
        filename = normalize_name(path.stem)

        if all(normalize_name(token) in filename for token in tokens):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"No CSV file found matching: {tokens}"
        )

    # Prefer the shortest path/name when multiple candidates exist
    candidates.sort(key=lambda path: (len(path.parts), len(path.name)))

    best = candidates[0]

    same_level = [
        path for path in candidates
        if len(path.parts) == len(best.parts)
    ]

    if len(same_level) > 1:
        raise ValueError(
            "Multiple possible files found:\n"
            + "\n".join(str(path) for path in same_level)
        )

    return best


def read_questionnaire(path):
    """Read questionnaire CSV and handle missing-value markers."""

    return pd.read_csv(
        path,
        na_values=MISSING_VALUES,
        keep_default_na=True
    )


def find_column(df, possible_names):
    """Find a column using alternative column names."""

    columns = {
        normalize_name(column): column
        for column in df.columns
    }

    for name in possible_names:
        key = normalize_name(name)

        if key in columns:
            return columns[key]

    raise KeyError(
        f"Could not find any of {possible_names}.\n"
        f"Available columns: {list(df.columns)}"
    )


def filter_visit_2(df, source_name):
    """Keep only Visit 2 records."""

    id_column = find_column(
        df,
        ["id", "participant_id", "participantid"]
    )

    visit_column = find_column(
        df,
        [
            "visit",
            "visit_number",
            "visitnumber",
            "visit_id",
            "visitid",
            "timepoint"
        ]
    )

    visit_values = (
        df[visit_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    valid_values = [
        "2",
        "2.0",
        "visit 2",
        "visit2",
        "v2",
        "second visit"
    ]

    filtered = df[visit_values.isin(valid_values)].copy()

    if filtered.empty:
        raise ValueError(
            f"No Visit 2 records found in {source_name}."
        )

    filtered[id_column] = (
        filtered[id_column]
        .astype(str)
        .str.strip()
    )

    return filtered, id_column


def build_features():

    print("Loading questionnaire datasets...")

    # Locate the three questionnaire files
    ipaq_path = find_csv_by_tokens(["ipaq"])

    sleep_path = find_csv_by_tokens(
        ["oviedo", "sleep", "questionnaire"]
    )

    dass_path = find_csv_by_tokens(["dass"])

    print("Reading files...")

    ipaq = read_questionnaire(ipaq_path)
    sleep = read_questionnaire(sleep_path)
    dass = read_questionnaire(dass_path)

    # Filter Visit 2
    ipaq, ipaq_id = filter_visit_2(ipaq, "IPAQ")
    sleep, sleep_id = filter_visit_2(sleep, "OSQ")
    dass, dass_id = filter_visit_2(dass, "DASS")

    print("Extracting selected features...")

    # IPAQ: total MET-minutes per week
    ipaq_column = find_column(
        ipaq,
        ["total_met", "totalmet"]
    )

    # OSQ: hours of sleep
    sleep_column = find_column(
        sleep,
        ["6a_hours_sleep", "6ahourssleep"]
    )

    # DASS: use existing stress score if available
    try:
        stress_column = find_column(
            dass,
            ["stress_score", "dass_stress_score"]
        )

        stress_values = pd.to_numeric(
            dass[stress_column],
            errors="coerce"
        )

    except KeyError:
        # DASS-21 stress subscale items
        stress_items = [1, 6, 8, 11, 12, 14, 18]

        item_columns = {}

        for column in dass.columns:
            name = normalize_name(column)

            match = re.search(
                r"(?:dass)?(?:21)?(?:item|q)?0*(\d+)$",
                name
            )

            if match:
                item_number = int(match.group(1))

                if item_number in stress_items:
                    item_columns[item_number] = column

        missing_items = [
            item for item in stress_items
            if item not in item_columns
        ]

        if missing_items:
            raise KeyError(
                f"Could not identify DASS stress items: {missing_items}"
            )

        stress_values = sum(
            pd.to_numeric(
                dass[item_columns[item]],
                errors="coerce"
            )
            for item in stress_items
        )

    # Create separate feature tables
    ipaq_features = pd.DataFrame({
        "id": ipaq[ipaq_id],
        "activity_met_min_week": pd.to_numeric(
            ipaq[ipaq_column],
            errors="coerce"
        )
    })

    sleep_features = pd.DataFrame({
        "id": sleep[sleep_id],
        "sleep_hours": pd.to_numeric(
            sleep[sleep_column],
            errors="coerce"
        )
    })

    dass_features = pd.DataFrame({
        "id": dass[dass_id],
        "stress_score": stress_values
    })

    # Check duplicate participant IDs
    for name, df in [
        ("IPAQ", ipaq_features),
        ("OSQ", sleep_features),
        ("DASS", dass_features)
    ]:

        if df["id"].duplicated().any():
            raise ValueError(
                f"Duplicate participant IDs found in {name}."
            )

    print("Merging datasets...")

    # Merge using participant ID
    merged = ipaq_features.merge(
        sleep_features,
        on="id",
        how="inner"
    )

    merged = merged.merge(
        dass_features,
        on="id",
        how="inner"
    )

    # Keep the required feature order
    merged = merged[
        ["id"] + FEATURES
    ]

    # Replace infinite values
    merged = merged.replace(
        [float("inf"), float("-inf")],
        pd.NA
    )

    rows_before_cleaning = len(merged)

    # Remove participants with missing selected features
    merged = merged.dropna(
        subset=FEATURES
    ).copy()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save original, unscaled feature values
    merged.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nFeature Engineering Completed!")
    print("--------------------------------")
    print(f"Rows after merging: {rows_before_cleaning}")
    print(f"Rows after cleaning: {len(merged)}")
    print(f"Removed rows: {rows_before_cleaning - len(merged)}")
    print(f"Saved file: {OUTPUT_FILE}")

    print("\nFinal Features:")
    for feature in FEATURES:
        print("-", feature)

    print("\nDataset Preview:")
    print(merged.head())

    return merged


if __name__ == "__main__":
    build_features()
