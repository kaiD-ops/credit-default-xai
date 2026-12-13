"""Download, clean and split the UCI 'Default of Credit Card Clients' (Taiwan, 2005) dataset.

Cleaning is purely row-wise / deterministic (no statistics are learned), so doing it before the split
cannot leak test information. The split is stratified and seeded, so every script sees the same test set.
"""
import io
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA, FEATURES, SEED, TARGET, TEST_SIZE

RAW_CSV = DATA / "credit_default_raw.csv"
XLS = DATA / "default of credit card clients.xls"
URLS = ["https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"]


def _from_xls(raw_bytes_or_path) -> pd.DataFrame:
    src = io.BytesIO(raw_bytes_or_path) if isinstance(raw_bytes_or_path, bytes) else raw_bytes_or_path
    df = pd.read_excel(src, header=1)                     # row 0 holds X1..X23 codes, row 1 the real names
    return df.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET})


def download() -> None:
    """Fetch the dataset once and cache it as data/credit_default_raw.csv."""
    DATA.mkdir(exist_ok=True)
    if RAW_CSV.exists():
        return
    if XLS.exists():                                       # manual download fallback
        df = _from_xls(XLS)
    else:
        df, last_err = None, None
        for url in URLS:
            try:
                blob = urllib.request.urlopen(url, timeout=60).read()
                if blob[:2] == b"PK":                      # zip archive
                    with zipfile.ZipFile(io.BytesIO(blob)) as z:
                        name = next(n for n in z.namelist() if n.endswith(".xls"))
                        blob = z.read(name)
                df = _from_xls(blob)
                break
            except Exception as e:                          # noqa: BLE001
                last_err = e
        if df is None:
            raise SystemExit(f"Download failed ({last_err}).\nDownload the .xls manually from "
                             "https://archive.ics.uci.edu/dataset/350 and save it as\n  " + str(XLS))
    df[["ID", *FEATURES, TARGET]].to_csv(RAW_CSV, index=False)
    print(f"saved {RAW_CSV} ({len(df)} rows)")


def load_raw() -> pd.DataFrame:
    download()
    return pd.read_csv(RAW_CSV)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["ID"], errors="ignore").copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})   # undocumented codes -> "other"
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})                  # undocumented code -> "other"
    df = df.drop_duplicates().reset_index(drop=True)                 # identical rows must not straddle train/test
    return df[[*FEATURES, TARGET]].astype("int64")


def get_split():
    df = clean(load_raw())
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


if __name__ == "__main__":
    Xtr, Xte, ytr, yte = get_split()
    print("train", Xtr.shape, "test", Xte.shape, "default rate train", round(ytr.mean(), 4))
