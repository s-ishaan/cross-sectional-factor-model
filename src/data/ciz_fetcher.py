"""
CRSP CIZ (Flat File Format 2.0) download, saved in the legacy SIZ shape.

CRSP stopped updating the legacy SIZ tables (crsp.dsf, dsedelist, dsi, stocknames)
after the December 2024 release; later data exists only in the CIZ tables. This
fetcher reads the CIZ tables and writes the same parquet files, with the same
columns, as WRDSFetcher, so nothing downstream changes.

Translations (each checked against SIZ on 2014-2024; see PREREGISTRATION_V2.md,
Addendum 1):

* stocknames <- crsp.stksecurityinfohist. shrcd is set to 11 for US common stock
  (sharetype NS, securitytype EQTY, securitysubtype COM, usincflg Y, issuertype
  ACOR/CORP) and 0 otherwise. exchcd is 1/2/3 for primaryexch N/A/Q when the
  security trades normally (conditionaltype RW/NW, tradingstatusflg A), else 0.
* dsedelist <- crsp.stkdelists. dlstcd is rebuilt from the CIZ delisting codes:
  mergers 200, exchange moves 300, liquidations 400, drops 500-series. Drops with
  one of the ten observed Shumway reasons get their legacy code; any other drop
  gets 599 (not a Shumway code, so a missing return is flagged UNRESOLVED).
* dsi <- crsp.inddlyseriesdata, index 1000200 (value-weighted, = vwretd) and
  1000201 (equal-weighted, = ewretd).
* dsf <- crsp.dsf_v2 with the columns renamed. CIZ daily returns do not include
  the delisting return, so the existing delisting adjustment still applies.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from src.data.wrds_fetcher import WRDSFetcher, _read_cached

logger = logging.getLogger(__name__)

FORMAT_MARKER = "_crsp_format.json"

COMMON_STOCK_SQL = (
    "sharetype = 'NS' AND securitytype = 'EQTY' AND securitysubtype = 'COM' "
    "AND usincflg = 'Y' AND issuertype IN ('ACOR', 'CORP')"
)
TRADING_SQL = "primaryexch IN ('N', 'A', 'Q') AND conditionaltype IN ('RW', 'NW') AND tradingstatusflg = 'A'"

EXCHANGE_CODES = {"N": 1, "A": 2, "Q": 3}
ACTION_GROUP = {"MER": 200, "GEX": 300, "GLI": 400, "GDR": 500}
# CIZ delreasontype for drops (GDR) -> legacy Shumway dlstcd, as observed on 2014-2024.
SHUMWAY_REASON_CODES = {
    "MVOT": 520, "SHLD": 551, "LP": 552, "INSC": 560, "INSF": 561,
    "CORQ": 570, "DERE": 573, "BKPY": 574, "DELQ": 580, "FING": 584,
}
OTHER_DROP_CODE = 599
UNKNOWN_ACTION_CODE = 900
VW_INDEX, EW_INDEX = 1000200, 1000201


# --- pure translations (tested without WRDS) ------------------------------------------

def names_to_legacy(df: pd.DataFrame) -> pd.DataFrame:
    """crsp.stksecurityinfohist rows -> crsp.stocknames columns."""
    out = pd.DataFrame({
        "permno": df["permno"].astype("int64"),
        "namedt": pd.to_datetime(df["secinfostartdt"]),
        "nameenddt": pd.to_datetime(df["secinfoenddt"]),
    })
    common = (
        df["sharetype"].eq("NS") & df["securitytype"].eq("EQTY") & df["securitysubtype"].eq("COM")
        & df["usincflg"].eq("Y") & df["issuertype"].isin(["ACOR", "CORP"])
    )
    trading = df["conditionaltype"].isin(["RW", "NW"]) & df["tradingstatusflg"].eq("A")
    exch = df["primaryexch"].map(EXCHANGE_CODES)
    out["shrcd"] = np.where(common, 11, 0).astype("float64")
    out["exchcd"] = np.where(trading & exch.notna(), exch, 0).astype("float64")
    out["siccd"] = pd.to_numeric(df["siccd"], errors="coerce")
    for legacy, ciz in (("ncusip", "cusip"), ("ticker", "ticker"), ("comnam", "issuernm"),
                        ("shrcls", "shareclass"), ("permco", "permco")):
        out[legacy] = df[ciz].to_numpy() if ciz in df.columns else None
    out["hexcd"] = exch.fillna(0).astype("float64").to_numpy()
    # keep the CIZ fields for audit
    for c in ("sharetype", "securitytype", "securitysubtype", "usincflg", "issuertype",
              "primaryexch", "conditionaltype", "tradingstatusflg"):
        out[c] = df[c].to_numpy()
    return out.sort_values(["permno", "namedt"], kind="mergesort").reset_index(drop=True)


def delisting_code(action, reason) -> int:
    """Legacy dlstcd for one CIZ delisting."""
    group = ACTION_GROUP.get(action)
    if group is None:
        return UNKNOWN_ACTION_CODE
    if group == 500:
        return SHUMWAY_REASON_CODES.get(reason, OTHER_DROP_CODE)
    return group


def delists_to_legacy(df: pd.DataFrame) -> pd.DataFrame:
    """crsp.stkdelists rows -> crsp.dsedelist columns."""
    codes = [delisting_code(a, r) for a, r in zip(df["delactiontype"], df["delreasontype"])]
    out = pd.DataFrame({
        "permno": df["permno"].astype("int64"),
        "dlstdt": pd.to_datetime(df["delistingdt"]),
        "dlstcd": pd.Series(codes, dtype="float64").to_numpy(),
        "dlprc": pd.to_numeric(df["deldtprc"], errors="coerce").to_numpy(),
        "dlpdt": pd.to_datetime(df["delnextdt"]).to_numpy(),
        "dlret": pd.to_numeric(df["delret"], errors="coerce").to_numpy(),
        "dlretx": np.nan,  # not in CIZ; DelistingAdjuster falls back to dlret
    })
    unknown = out["dlstcd"].eq(UNKNOWN_ACTION_CODE)
    if unknown.any():
        logger.warning("%d CIZ delistings have an unrecognised action type; coded %d (not Shumway).",
                       int(unknown.sum()), UNKNOWN_ACTION_CODE)
    return out.sort_values(["permno", "dlstdt"], kind="mergesort").reset_index(drop=True)


def index_to_legacy(df: pd.DataFrame) -> pd.DataFrame:
    """crsp.inddlyseriesdata rows for the two market indices -> crsp.dsi columns."""
    frames = []
    for indno, prefix in ((VW_INDEX, "vw"), (EW_INDEX, "ew")):
        part = df[df["indno"].astype("int64") == indno]
        frames.append(pd.DataFrame({
            f"{prefix}retd": pd.to_numeric(part["dlytotret"], errors="coerce").to_numpy(),
            f"{prefix}retx": pd.to_numeric(part["dlyprcret"], errors="coerce").to_numpy(),
        }, index=pd.to_datetime(part["dlycaldt"]).to_numpy()))
    out = pd.concat(frames, axis=1).sort_index()
    out.index.name = "date"
    out = out.reset_index()
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    return out[["date", "vwretd", "vwretx", "ewretd", "ewretx"]]


def dsf_to_legacy(df: pd.DataFrame) -> pd.DataFrame:
    """crsp.dsf_v2 rows -> crsp.dsf columns."""
    rename = {"dlycaldt": "date", "dlyprc": "prc", "dlyret": "ret", "dlyretx": "retx",
              "dlyvol": "vol", "dlycumfacpr": "cfacpr", "dlycumfacshr": "cfacshr"}
    out = df.rename(columns=rename)[["permno", "date", "prc", "ret", "retx", "vol", "shrout", "cfacpr", "cfacshr"]].copy()
    out["permno"] = out["permno"].astype("int64")
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    for c in ("prc", "ret", "retx", "vol", "shrout", "cfacpr", "cfacshr"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.sort_values(["permno", "date"], kind="mergesort").reset_index(drop=True)


def check_cache_format(output_dir: Path, wanted: str) -> None:
    """Refuse to mix SIZ and CIZ files in one cache folder."""
    marker = output_dir / FORMAT_MARKER
    have = json.loads(marker.read_text())["crsp_format"] if marker.exists() else None
    if have is None and (output_dir / "crsp_dsf.parquet").exists():
        have = "siz"  # folders made before this module existed hold SIZ files
    if have is not None and have != wanted:
        raise ValueError(
            f"{output_dir} holds CRSP {have.upper()} files but {wanted.upper()} was requested. "
            "Use a new --wrds-cache-dir for each CRSP format."
        )


# --- fetcher --------------------------------------------------------------------------

class CIZWRDSFetcher(WRDSFetcher):
    """WRDSFetcher that reads the CRSP CIZ tables and saves them in the SIZ shape."""

    CRSP_FORMAT = "ciz"

    def __init__(self, output_dir: str | Path = "data/raw", wrds_username: Optional[str] = None) -> None:
        super().__init__(output_dir=output_dir, wrds_username=wrds_username)
        check_cache_format(self.output_dir, "ciz")
        (self.output_dir / FORMAT_MARKER).write_text(json.dumps({"crsp_format": "ciz"}))

    def _query(self, sql: str, date_cols: Sequence[str]) -> pd.DataFrame:
        db = self._get_connection()
        try:
            return db.raw_sql(sql, date_cols=list(date_cols))
        finally:
            self._close(db)

    def fetch_stocknames(self, force_reload: bool = False) -> pd.DataFrame:
        file_path = self.output_dir / "crsp_stocknames.parquet"
        if file_path.exists() and not force_reload:
            return _read_cached(file_path)
        raw = self._query("""
            SELECT permno, secinfostartdt, secinfoenddt, sharetype, securitytype, securitysubtype,
                   usincflg, issuertype, primaryexch, conditionaltype, tradingstatusflg,
                   siccd, cusip, ticker, issuernm, shareclass, permco
            FROM crsp.stksecurityinfohist
            ORDER BY permno, secinfostartdt;
        """, ["secinfostartdt", "secinfoenddt"])
        df = names_to_legacy(raw)
        df.to_parquet(file_path, index=False)
        return df

    def fetch_dsedelist(self, start_date: str = WRDSFetcher.DEFAULT_START_DATE,
                        end_date: str = WRDSFetcher.DEFAULT_END_DATE, force_reload: bool = False) -> pd.DataFrame:
        file_path = self.output_dir / "crsp_dsedelist.parquet"
        if file_path.exists() and not force_reload:
            return _read_cached(file_path)
        raw = self._query(f"""
            SELECT permno, delistingdt, deldtprc, delnextdt, delret,
                   delactiontype, delstatustype, delreasontype, delpaymenttype
            FROM crsp.stkdelists
            WHERE delistingdt >= '{start_date}' AND delistingdt <= '{end_date}'
            ORDER BY permno, delistingdt;
        """, ["delistingdt", "delnextdt"])
        df = delists_to_legacy(raw)
        df.to_parquet(file_path, index=False)
        return df

    def fetch_dsi(self, start_date: str = WRDSFetcher.DEFAULT_START_DATE,
                  end_date: str = WRDSFetcher.DEFAULT_END_DATE, force_reload: bool = False) -> pd.DataFrame:
        file_path = self.output_dir / "crsp_dsi.parquet"
        if file_path.exists() and not force_reload:
            return _read_cached(file_path)
        raw = self._query(f"""
            SELECT indno, dlycaldt, dlytotret, dlyprcret
            FROM crsp.inddlyseriesdata
            WHERE indno IN ({VW_INDEX}, {EW_INDEX})
              AND dlycaldt >= '{start_date}' AND dlycaldt <= '{end_date}'
            ORDER BY dlycaldt, indno;
        """, ["dlycaldt"])
        df = index_to_legacy(raw)
        df.to_parquet(file_path, index=False)
        return df

    def fetch_dsf(self, start_date: str = WRDSFetcher.DEFAULT_START_DATE,
                  end_date: str = WRDSFetcher.DEFAULT_END_DATE, permnos: Optional[Sequence[int]] = None,
                  filter_common_stocks: bool = True, force_reload: bool = False) -> pd.DataFrame:
        file_path = self.output_dir / "crsp_dsf.parquet"
        if file_path.exists() and not force_reload:
            return _read_cached(file_path)
        where = f"WHERE dlycaldt >= '{start_date}' AND dlycaldt <= '{end_date}'"
        if permnos is not None:
            where += " AND permno IN (" + ", ".join(str(int(p)) for p in permnos) + ")"
        elif filter_common_stocks:
            where += f"""
              AND permno IN (
                  SELECT DISTINCT permno FROM crsp.stksecurityinfohist
                  WHERE {COMMON_STOCK_SQL} AND {TRADING_SQL}
                    AND secinfostartdt <= '{end_date}' AND secinfoenddt >= '{start_date}')"""
        raw = self._query(f"""
            SELECT permno, dlycaldt, dlyprc, dlyret, dlyretx, dlyvol, shrout, dlycumfacpr, dlycumfacshr
            FROM crsp.dsf_v2
            {where}
            ORDER BY permno, dlycaldt;
        """, ["dlycaldt"])
        df = dsf_to_legacy(raw)
        df.to_parquet(file_path, index=False)
        return df
