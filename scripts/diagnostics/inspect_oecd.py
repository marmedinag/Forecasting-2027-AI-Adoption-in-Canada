
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]

import pandas as pd

# 1. Load only the first column (row labels) and header to inspect codes fast
df_oecd = pd.read_csv((REPO_ROOT / "data/raw/2024_SML.csv"), index_col=0, nrows=5)
print("Total columns in file:", len(df_oecd.columns))

# Filter columns belonging to Canada (CAN_)
can_cols = [c for c in df_oecd.columns if str(c).startswith("CAN_")]
print(f"\nCanada columns ({len(can_cols)}):")
print(can_cols)

# 2. Now load only the index column (row names) to see USA tech sectors
row_labels = pd.read_csv((REPO_ROOT / "data/raw/2024_SML.csv"), usecols=[0]).iloc[:, 0].astype(str)
usa_rows = [r for r in row_labels if r.startswith("USA_")]
print(f"\nUSA rows ({len(usa_rows)}):")
print(usa_rows)

# 3. Also check the total/output row name at the bottom of the table
print("\nLast 10 row labels (to find Total Intermediate / Output):")
print(list(row_labels.tail(10)))