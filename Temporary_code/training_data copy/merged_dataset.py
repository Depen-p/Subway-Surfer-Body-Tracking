
import pandas as pd
from pathlib import Path

# Lokasi folder tempat script ini berada
data_folder = Path(__file__).parent

# Cari semua frames_labeled.csv di dalam subfolder
csv_files = list(data_folder.rglob("frames_labeled.csv"))

print("CSV files found:", len(csv_files))

all_data = []

for file in csv_files:
    print("Reading:", file)

    df = pd.read_csv(file)
    all_data.append(df)

if not all_data:
    print("No CSV files found!")

else:
    merged_data = pd.concat(all_data, ignore_index=True)

    # Simpan hasil gabungan
    merged_data.to_csv(
        data_folder / "merged_dataset.csv",
        index=False
    )

    print("\nSuccessfully merged!")
    print("Total files:", len(csv_files))
    print("Total rows:", len(merged_data))
    print("Total columns:", len(merged_data.columns))
