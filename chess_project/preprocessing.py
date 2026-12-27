import re
import numpy as np

RE_ANQUAN = re.compile(r"x")
RE_CHIEU = re.compile(r"\+")
RE_NHAPTHANHXA = re.compile(r"O-O-O")
RE_NHAPTHANHGAN = re.compile(r"(?<!-)O-O(?!-O)")
RE_PHONGCAP = re.compile(r"=")

CORE_COLUMNS = ["white_rating", "black_rating", "turns", "winner", "moves", "opening_eco"]
IQR_COLUMNS = ["turns", "white_rating", "black_rating"]

def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates(subset="game_id").reset_index(drop=True)
    return df, before - len(df)
def handle_missing_values(df):
    before = len(df)
    df = df.dropna(subset=CORE_COLUMNS).copy()
    if "opening_name" in df.columns:
        df["opening_name"] = df["opening_name"].fillna("Unknown")
    return df.reset_index(drop=True), before - len(df)
def remove_outliers_iqr(df, columns=IQR_COLUMNS, factor=1.5):
    giu = np.ones(len(df), dtype=bool)
    bounds = {}
    for column in columns:
        q1, q3 = np.percentile(df[column].to_numpy(dtype=float), [25, 75])
        iqr = q3 - q1
        thap, cao = q1 - factor * iqr, q3 + factor * iqr
        giu &= df[column].between(thap, cao).to_numpy()
        bounds[column] = (round(float(thap), 2), round(float(cao), 2))
    return df[giu].reset_index(drop=True), bounds
def clean_data(df):
    report = {"rows_start": len(df)}
    df, report["duplicates_removed"] = remove_duplicates(df)
    df, report["missing_removed"] = handle_missing_values(df)
    truoc_iqr = len(df)
    df, report["iqr_bounds"] = remove_outliers_iqr(df)
    report["outliers_removed"] = truoc_iqr - len(df)
    report["rows_end"] = len(df)
    return df, report
def extract_move_features(df):
    out = df.copy()
    nuocdi = out["moves"]
    out["anquan"] = nuocdi.map(lambda m: len(RE_ANQUAN.findall(m)))
    out["chieutuong"] = nuocdi.map(lambda m: len(RE_CHIEU.findall(m)))
    out["nhapthanhgan"] = nuocdi.map(lambda m: len(RE_NHAPTHANHGAN.findall(m)))
    out["nhapthanhxa"] = nuocdi.map(lambda m: len(RE_NHAPTHANHXA.findall(m)))
    out["phongcap"] = nuocdi.map(lambda m: len(RE_PHONGCAP.findall(m)))
    return out

def add_elo_features(df):
    out = df.copy()
    trang = out["white_rating"].to_numpy(dtype=float)
    den = out["black_rating"].to_numpy(dtype=float)
    trungbinh = (trang + den) / 2
    out["chenhlechelo"] = trang - den
    out["elotrungbinh"] = trungbinh
    out["trinhdo"] = np.select(
        [trungbinh < 1400, trungbinh < 1700, trungbinh < 2000],
        ["moi", "trungbinh", "kha"],
        default="gioi",
    )
    return out
def add_opening_features(df, book):
    out = df.copy()
    out["nhomkhaicuoc"] = out["opening_eco"].map(book.group_of)
    out["hokhaicuoc"] = out["opening_eco"].map(book.family_of)
    return out
def build_features(df, book):
    df = extract_move_features(df)
    df = add_elo_features(df)
    return add_opening_features(df, book)