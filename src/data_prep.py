# GenAI-assisted (Claude): code written together with Claude, reviewed and run by Levona Tal.
"""
Flow 1 - data preparation for the Bituach-Net project.

Every function here applies FIXED rules (nothing is learned from the data),
so the same steps can be run on any new raw file without leakage.
Steps that learn from the data (imputation, scaling, encoding) live in the
sklearn Pipeline of the modelling notebook and are fitted on train only.

Typical use:
    from src.data_prep import *
    df = load_raw(PATHS)
    df = clean_monthly(df)
    df, track_map = assign_tracks(df)
    annual = aggregate_annual(df)
    data = build_target(annual, months_in_year(df))
    final = filter_and_split(data)
"""
import re

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
PATHS = {
    "1999-2022": "data/raw/bituach-net1999-2022 (1).csv",
    "2023":      "data/raw/bituach-net2023 (1).csv",
    "2024+":     "data/raw/file (3).csv",
}

EXPOSURE_RANGE = (-50, 150)     # % of assets outside this range -> NaN (tiny-asset artefacts)
MIN_PEERS = 4                   # min. funds in a track-year for its median to be meaningful
USE_PARTIAL_LAST_YEAR = False   # True: also use the incomplete last year (2026) as a target year
FIRST_FEATURE_YEAR = 2010       # exposures are 100% missing before 2010
TRAIN_END = 2018                # train: feature years 2010-2018
GAP_YEARS = [2019]              # left out: its labels (2020 returns) overlap the test period
TEST_START = 2020               # test: feature years 2020 onward
EXPOSURES = {
    "STOCK_MARKET_EXPOSURE": "STOCK_EXPOSURE_PCT",
    "FOREIGN_EXPOSURE": "FOREIGN_EXPOSURE_PCT",
    "FOREIGN_CURRENCY_EXPOSURE": "FX_EXPOSURE_PCT",
}
COMPANY_ALIASES = {
    'הפניקס הישראלי חברה לביטוח בע"מ': 'הפניקס חברה לביטוח בע"מ',
}
DROP_COLS = ["PARENT_COMPANY_LEGAL_ID", "SOURCE_FILE",
             "STOCK_MARKET_EXPOSURE", "FOREIGN_EXPOSURE", "FOREIGN_CURRENCY_EXPOSURE"]

FEATURES_NUM = ["ANNUAL_RETURN", "MONTHLY_VOL", "WORST_MONTH", "BEST_MONTH", "NEG_MONTHS",
                "AVG_ASSETS", "END_ASSETS", "ASSET_GROWTH", "MGMT_FEE", "DEPOSIT_FEE",
                "YIELD_3Y", "YIELD_5Y", "STD_REPORTED", "ALPHA", "SHARPE",
                "LIQUID_PCT", "STOCK_EXPOSURE_PCT", "FOREIGN_EXPOSURE_PCT", "FX_EXPOSURE_PCT",
                "FUND_AGE", "IS_PASSIVE"]
FEATURES_CAT = ["INVESTMENT_TRACK", "PARENT_COMPANY_NAME", "FUND_CLASSIFICATION"]
LEAKAGE_COLS = ["NEXT_YEAR_RETURN", "NEXT_TRACK_MEDIAN", "NEXT_TRACK_N"]   # never use as features

# --------------------------------------------------------------------------
# Investment-track rules (ordered: the first matching rule wins)
# --------------------------------------------------------------------------
NON_HEB = r"(?<![\u0590-\u05FF])"   # 'כשר' must not be part of a word (e.g. 'הכשרה')

TRACK_RULES = [
    ("legacy_profit_sharing", r"קרן [חטי]'?"),
    ("age_under_50",      r"(לבני|לגילאי|בני)\s*(עד\s*)?50\s*(ומטה)?(?!\s*(עד|-)\s*60)"),
    ("age_50_60",         r"50\s*(עד|-)\s*60"),
    ("age_60_plus",       r"60\s*ומעלה"),
    ("annuitants",        r"בסיסי למקבלי קצבה"),
    ("sp500",             r"s\s*(and|&)?\s*p\s*500|500\s*s&p"),
    ("halacha",           r"הלכה|שריעה|" + NON_HEB + r"כשר"),
    ("foreign",           r'חו"ל|מט"ח|מט"חי|דולר|אסיה|גלובלי|יורוסטוקס|msci|embi|iboxx|barclays'),
    ("bonds_with_equity", r'עד \d+%\s*(ב?מניות)|\d+%\s*במניות|אג"ח עם מניות|כללי [12](?!\d)'),
    ("gov_bonds",         r"ממשל|מדינה|צמוד(י)? מדד"),
    ("bonds",             r'תל בונד|אג"ח|אשראי|פקדונות|פיקדונות'),
    ("money_market",      r'כספי|שקלי|שיקלי|מק"מ|ליבור'),
    ("equity",            r'מני|ת"א|תל אביב|דיווידנד|אנרגיה|פיננסים|הוני'),
    ("general",           r"כללי|מעורב|משולב|גמיש|קיימות|שיטת|מנוהל|תעודות סל|ניהול אישי|גמלא|פאסיבי"),
]
PASSIVE_RE = r"עוקב|מחקה|פאסיבי"
FOREIGN_EQUITY_RE = r"מני|msci|יורוסטוקס|אסיה"

# Funds whose name is misleading - reassigned by their actual stock exposure (2010+)
TRACK_OVERRIDES = {
    113:   "equity",             # Excellence "general 1" - actually ~92% stocks
    15206: "equity",             # Sharia - no bonds allowed, ~90% stocks
    14211: "equity",             # Harel sustainability - ~87% stocks
    14675: "equity",             # Menora sustainability - ~77% stocks
    20:    "general",            # Migdal general 3 (up to 65% stocks)
    112:   "bonds_with_equity",  # Clal managed bonds 5 - ~48% stocks
    105:   "bonds_with_equity",  # Excellence managed bonds 4 - ~44% stocks
    111:   "bonds_with_equity",  # Clal managed bonds 3 - ~29% stocks
    46:    "bonds_with_equity",  # Phoenix bonds 2 (at least 50% bonds) - ~37% stocks
    3:     "bonds_with_equity",  # IDI gov bonds 50 - ~38% stocks
}


# --------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------
def load_csv(path):
    """Read one raw file, trying the encodings used on data.gov.il."""
    for enc in ["utf-8-sig", "cp1255", "iso-8859-8"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path}")


def load_raw(paths=PATHS, verbose=True):
    """Load all raw files and stack them into one monthly table.

    Some files have CURRENT_DATE (the download date, not a data field)
    instead of REPORTING_YEAR; it is dropped and the year is rebuilt
    from REPORT_PERIOD (YYYYMM).
    """
    frames = []
    for name, path in paths.items():
        d = load_csv(path)
        if "CURRENT_DATE" in d.columns:
            d = d.drop(columns="CURRENT_DATE")
        if "REPORTING_YEAR" not in d.columns:
            d["REPORTING_YEAR"] = d["REPORT_PERIOD"] // 100
        d["SOURCE_FILE"] = name
        frames.append(d)
        if verbose:
            print(f"{name:10s} shape={d.shape}")

    cols = set(frames[0].columns)
    assert all(set(f.columns) == cols for f in frames), "column mismatch between files"
    df = pd.concat(frames, ignore_index=True)
    assert (df["REPORTING_YEAR"] == df["REPORT_PERIOD"] // 100).all()
    if verbose:
        print("Combined:", df.shape)
    return df


# --------------------------------------------------------------------------
# 2. Cleaning the monthly table
# --------------------------------------------------------------------------
def clean_text(s):
    """Tabs / repeated spaces / Hebrew gershayim -> one normal form."""
    s = str(s).replace("\t", " ").replace("״", '"')
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def clean_monthly(df, exposure_range=EXPOSURE_RANGE, verbose=True):
    """All row-level cleaning rules of flow 1. Returns a new DataFrame."""
    df = df.copy()

    # duplicates on the natural key (fund, month)
    n_dup = df.duplicated(["FUND_ID", "REPORT_PERIOD"]).sum()
    df = df.drop_duplicates(["FUND_ID", "REPORT_PERIOD"], keep="last")

    # dates
    df["REPORT_DATE"] = pd.to_datetime(df["REPORT_PERIOD"].astype(str), format="%Y%m")
    df["YEAR"] = df["REPORT_DATE"].dt.year
    df["MONTH"] = df["REPORT_DATE"].dt.month
    df = df.drop(columns="REPORTING_YEAR")

    # text
    for col in ["FUND_NAME", "PARENT_COMPANY_NAME", "FUND_CLASSIFICATION"]:
        df[col] = df[col].map(clean_text)
    df["PARENT_COMPANY_NAME"] = df["PARENT_COMPANY_NAME"].replace(COMPANY_ALIASES)

    # empty funds: assets <= 0 -> NaN, and their 0% yields are not real yields
    empty_fund = df["TOTAL_ASSETS"] <= 0
    empty_zero_yield = empty_fund & (df["MONTHLY_YIELD"] == 0)
    df.loc[empty_zero_yield, "MONTHLY_YIELD"] = np.nan
    df.loc[empty_fund, "TOTAL_ASSETS"] = np.nan

    # negative deposit fee (-0.01) is rounding noise around 0
    neg_fee = df["AVG_DEPOSIT_FEE"] < 0
    df.loc[neg_fee, "AVG_DEPOSIT_FEE"] = 0

    # exposures are amounts in NIS millions, not percentages -> % of assets
    n_bad_exposure = {}
    for src, dst in EXPOSURES.items():
        df[dst] = df[src] / df["TOTAL_ASSETS"] * 100
        bad = (df[dst] < exposure_range[0]) | (df[dst] > exposure_range[1])
        df.loc[bad, dst] = np.nan
        n_bad_exposure[dst] = int(bad.sum())

    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df = df.sort_values(["FUND_ID", "REPORT_DATE"]).reset_index(drop=True)

    if verbose:
        print(f"Duplicate (fund, month) rows removed: {n_dup}")
        print(f"Empty-fund rows (assets -> NaN): {empty_fund.sum()} "
              f"| of which 0% yield -> NaN: {empty_zero_yield.sum()}")
        print(f"Negative deposit fees set to 0: {neg_fee.sum()}")
        print(f"Implausible exposure ratios -> NaN: {n_bad_exposure}")
        print("Clean monthly table:", df.shape)
    return df


# --------------------------------------------------------------------------
# 3. Investment track
# --------------------------------------------------------------------------
def classify_track(name):
    """Map one fund name to an investment track (first matching rule wins)."""
    n = name.lower()
    if re.search(r'ללא אג"ח', n):          # "equity without bonds"
        return "equity"
    for label, pattern in TRACK_RULES:
        if re.search(pattern, n):
            return label
    return "other"


def assign_tracks(df, overrides=TRACK_OVERRIDES, verbose=True):
    """Add INVESTMENT_TRACK and IS_PASSIVE to the monthly table.

    The track is derived from each fund's LATEST name, so every fund has
    one fixed track for all years. Returns (df, track_map).
    """
    latest_name = df.sort_values("REPORT_DATE").groupby("FUND_ID")["FUND_NAME"].last()
    track_map = latest_name.to_frame("FUND_NAME_LATEST")
    track_map["INVESTMENT_TRACK"] = track_map["FUND_NAME_LATEST"].map(classify_track)
    track_map["IS_PASSIVE"] = (track_map["FUND_NAME_LATEST"].str.lower()
                               .str.contains(PASSIVE_RE).astype(int))

    foreign_equity = ((track_map["INVESTMENT_TRACK"] == "foreign") &
                      track_map["FUND_NAME_LATEST"].str.lower().str.contains(FOREIGN_EQUITY_RE))
    track_map.loc[foreign_equity, "INVESTMENT_TRACK"] = "foreign_equity"

    for fid, track in overrides.items():
        if fid in track_map.index:
            track_map.loc[fid, "INVESTMENT_TRACK"] = track
    track_map["TRACK_SOURCE"] = np.where(track_map.index.isin(list(overrides)),
                                         "manual_override", "name_rule")

    df = df.drop(columns=["INVESTMENT_TRACK", "IS_PASSIVE"], errors="ignore")
    df["INVESTMENT_TRACK"] = df["FUND_ID"].map(track_map["INVESTMENT_TRACK"])
    df["IS_PASSIVE"] = df["FUND_ID"].map(track_map["IS_PASSIVE"])

    if verbose:
        print(f"Tracks: {track_map['INVESTMENT_TRACK'].nunique()} | "
              f"moved to foreign_equity: {foreign_equity.sum()} | "
              f"manual overrides: {len(overrides)} | passive funds: {track_map['IS_PASSIVE'].sum()}")
    return df, track_map


# --------------------------------------------------------------------------
# 4. Fund-year aggregation
# --------------------------------------------------------------------------
def compound(r):
    """Annual return from monthly returns (in %): prod(1 + r/100) - 1."""
    r = r.dropna()
    return (np.prod(1 + r / 100) - 1) * 100


def months_in_year(df):
    """Number of months present in the data for each calendar year."""
    return df.groupby("YEAR")["MONTH"].nunique()


def aggregate_annual(df, verbose=True):
    """12 monthly rows per fund-year -> 1 row with yearly features."""
    g = df.sort_values("REPORT_DATE").groupby(["FUND_ID", "YEAR"])
    annual = g.agg(
        FUND_NAME=("FUND_NAME", "last"),
        PARENT_COMPANY_NAME=("PARENT_COMPANY_NAME", "last"),   # company of THAT year
        FUND_CLASSIFICATION=("FUND_CLASSIFICATION", "last"),
        INVESTMENT_TRACK=("INVESTMENT_TRACK", "first"),
        IS_PASSIVE=("IS_PASSIVE", "first"),
        N_MONTHS=("MONTHLY_YIELD", "count"),
        ANNUAL_RETURN=("MONTHLY_YIELD", compound),
        YTD_LAST=("YEAR_TO_DATE_YIELD", "last"),
        MONTHLY_VOL=("MONTHLY_YIELD", "std"),
        WORST_MONTH=("MONTHLY_YIELD", "min"),
        BEST_MONTH=("MONTHLY_YIELD", "max"),
        NEG_MONTHS=("MONTHLY_YIELD", lambda s: (s < 0).sum()),
        AVG_ASSETS=("TOTAL_ASSETS", "mean"),
        START_ASSETS=("TOTAL_ASSETS", "first"),
        END_ASSETS=("TOTAL_ASSETS", "last"),
        MGMT_FEE=("AVG_ANNUAL_MANAGEMENT_FEE", "mean"),
        DEPOSIT_FEE=("AVG_DEPOSIT_FEE", "mean"),
        YIELD_3Y=("YIELD_TRAILING_3_YRS", "last"),
        YIELD_5Y=("YIELD_TRAILING_5_YRS", "last"),
        STD_REPORTED=("STANDARD_DEVIATION", "last"),
        ALPHA=("ALPHA", "last"),
        SHARPE=("SHARPE_RATIO", "last"),
        LIQUID_PCT=("LIQUID_ASSETS_PERCENT", "mean"),
        STOCK_EXPOSURE_PCT=("STOCK_EXPOSURE_PCT", "mean"),
        FOREIGN_EXPOSURE_PCT=("FOREIGN_EXPOSURE_PCT", "mean"),
        FX_EXPOSURE_PCT=("FX_EXPOSURE_PCT", "mean"),
    ).reset_index()

    # a return is only comparable if the fund reported every month of the year
    annual["FULL_YEAR"] = annual["N_MONTHS"] == annual["YEAR"].map(months_in_year(df))
    annual.loc[~annual["FULL_YEAR"], "ANNUAL_RETURN"] = np.nan

    annual["ASSET_GROWTH"] = annual["END_ASSETS"] / annual["START_ASSETS"] - 1
    annual.loc[~np.isfinite(annual["ASSET_GROWTH"]), "ASSET_GROWTH"] = np.nan

    first_year = df.groupby("FUND_ID")["YEAR"].min()
    annual["FUND_AGE"] = annual["YEAR"] - annual["FUND_ID"].map(first_year)

    if verbose:
        chk = annual.dropna(subset=["ANNUAL_RETURN", "YTD_LAST"])
        gap = (chk["ANNUAL_RETURN"] - chk["YTD_LAST"]).abs()
        print(f"Fund-year table: {annual.shape} | full years: {annual['FULL_YEAR'].sum()}")
        print(f"Compounded vs reported YTD - median gap {gap.median():.3f}, "
              f"within 0.1pp: {(gap < 0.1).mean():.1%}")
    return annual


# --------------------------------------------------------------------------
# 5. Target: is next year's return above the median of the fund's track?
# --------------------------------------------------------------------------
def build_target(annual, months_per_year, min_peers=MIN_PEERS,
                 use_partial_last_year=USE_PARTIAL_LAST_YEAR, verbose=True):
    """Attach TARGET (from year t+1) to the features of year t.

    NEXT_YEAR_RETURN / NEXT_TRACK_MEDIAN / NEXT_TRACK_N are kept for
    analysis only - they contain the answer and must never be features.
    """
    target_ok = annual["FULL_YEAR"].copy()
    if not use_partial_last_year:
        target_ok &= annual["YEAR"].map(months_per_year) == 12
    peers = annual[target_ok & annual["ANNUAL_RETURN"].notna()]

    track_stats = (peers.groupby(["INVESTMENT_TRACK", "YEAR"])["ANNUAL_RETURN"]
                   .agg(TRACK_MEDIAN="median", TRACK_N="count").reset_index())
    nxt = peers[["FUND_ID", "YEAR", "INVESTMENT_TRACK", "ANNUAL_RETURN"]].merge(
        track_stats, on=["INVESTMENT_TRACK", "YEAR"])
    nxt = nxt[nxt["TRACK_N"] >= min_peers]
    nxt["TARGET"] = (nxt["ANNUAL_RETURN"] > nxt["TRACK_MEDIAN"]).astype(int)
    nxt = nxt.rename(columns={"ANNUAL_RETURN": "NEXT_YEAR_RETURN",
                              "TRACK_MEDIAN": "NEXT_TRACK_MEDIAN",
                              "TRACK_N": "NEXT_TRACK_N"})
    nxt["YEAR"] = nxt["YEAR"] - 1    # label of year t+1 -> row of year t

    data = annual.merge(nxt.drop(columns="INVESTMENT_TRACK"), on=["FUND_ID", "YEAR"], how="inner")
    if verbose:
        print(f"Rows with a target: {len(data)} | share TARGET=1: {data['TARGET'].mean():.3f} "
              f"| years {data['YEAR'].min()}-{data['YEAR'].max()}")
    return data


# --------------------------------------------------------------------------
# 6. Filtering and chronological split
# --------------------------------------------------------------------------
def filter_and_split(data, first_year=FIRST_FEATURE_YEAR,
                     train_end=TRAIN_END, gap_years=GAP_YEARS, test_start=TEST_START):
    """Keep full feature years from first_year on, drop 'other', add SPLIT
    (train / gap / test). Gap rows stay in the file but are not used by the models."""
    final = data[(data["YEAR"] >= first_year) & data["FULL_YEAR"] &
                 (data["INVESTMENT_TRACK"] != "other")].copy()
    final["SPLIT"] = np.select(
        [final["YEAR"] <= train_end, final["YEAR"].isin(gap_years), final["YEAR"] >= test_start],
        ["train", "gap", "test"], "unused")
    return final


def output_table(final):
    """Columns saved to data/processed/fund_year_dataset.csv."""
    return final[["FUND_ID", "FUND_NAME", "YEAR", "SPLIT"] + FEATURES_CAT + FEATURES_NUM
                 + ["TARGET"] + LEAKAGE_COLS]


def run_all(paths=PATHS, verbose=False):
    """Whole flow 1 in one call: raw files -> (monthly, track_map, annual, data, final)."""
    df = clean_monthly(load_raw(paths, verbose=verbose), verbose=verbose)
    df, track_map = assign_tracks(df, verbose=verbose)
    annual = aggregate_annual(df, verbose=verbose)
    data = build_target(annual, months_in_year(df), verbose=verbose)
    final = filter_and_split(data)
    return df, track_map, annual, data, final
