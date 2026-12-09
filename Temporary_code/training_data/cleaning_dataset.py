
import pandas as pd
from pathlib import Path

# =====================================
# 1. READ MERGED DATASET
# =====================================

folder = Path(__file__).parent

df = pd.read_csv(folder / "merged_dataset.csv")

print("Original dataset:", len(df), "rows")


# =====================================
# 2. CLEAN COLUMN NAMES
# =====================================

df.columns = df.columns.str.strip()


# =====================================
# 3. CLEAN LABEL
# =====================================

df["label"] = (
    df["label"]
    .astype("string")
    .str.strip()
    .str.upper()
)

# Remove empty labels
df = df.dropna(subset=["label"])
df = df[df["label"] != ""]


# =====================================
# 4. REMOVE SKIP LABEL
# =====================================

df = df[df["label"] != "SKIP"].copy()


# =====================================
# 5. REMOVE INVALID TRACKING
# =====================================

df["tracking_ok"] = pd.to_numeric(
    df["tracking_ok"],
    errors="coerce"
)

df = df[df["tracking_ok"] == 1].copy()


# =====================================
# 6. REMOVE DUPLICATE HEADER ROWS
# =====================================

df["frame_index"] = pd.to_numeric(
    df["frame_index"],
    errors="coerce"
)

df["time_seconds"] = pd.to_numeric(
    df["time_seconds"],
    errors="coerce"
)

df = df.dropna(
    subset=["frame_index", "time_seconds"]
)


# =====================================
# 7. CONVERT FEATURES TO NUMERIC
# =====================================

feature_columns = [
    col for col in df.columns
    if col.endswith("_x")
    or col.endswith("_y")
    or col in [
        "head_offset",
        "hip_rise",
        "left_foot_rise",
        "right_foot_rise"
    ]
]

for col in feature_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


# =====================================
# 8. REMOVE ROWS WITH MISSING FEATURES
# =====================================

df = df.dropna(subset=feature_columns)


# =====================================
# 9. SAVE CLEANED DATASET
# =====================================

output_path = folder / "cleaned_dataset.csv"

df.to_csv(output_path, index=False)


# =====================================
# 10. DISPLAY CLEANING RESULTS
# =====================================

print("\n========== CLEANING RESULTS ==========")

print("Original rows:", len(pd.read_csv(folder / "merged_dataset.csv")))
print("Cleaned rows:", len(df))
print("Removed rows:", len(pd.read_csv(folder / "merged_dataset.csv")) - len(df))

print("\nActivity distribution:")
print(df["label"].value_counts())

print("\nRemaining columns:", len(df.columns))

print("\nCleaned dataset saved successfully!")
print("Output:", output_path)
