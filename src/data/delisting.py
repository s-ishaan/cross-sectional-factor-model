"""
CRSP Delisting Return Adjustment Engine.

Reconciles CRSP Daily Stock File (dsf) returns with CRSP Delisting Events (dsedelist)
following Shumway (1997) and Beaver, McNichols & Rhie (2005), with strict
dlstcd-scoped Shumway imputation, UNRESOLVED audit logging, and sensitivity toggles.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


class CRSPDelistingAdjuster:
    """Adjusts CRSP daily stock returns for terminal delisting settlements.

    Compounds final trading-day returns with delisting returns on dlstdt, applies
    Shumway exchange-specific distress imputation (-30% NYSE/AMEX, -55% NASDAQ)
    strictly to dlstcd in {500, 520, 551-574, 580, 584}, flags all other missing
    delisting returns (including mergers 200-299 and other 500-series codes) as
    UNRESOLVED in an audit log (setting numeric dlret=0.0 in baseline so compounding
    does not propagate NaNs), and supports -100% pessimistic and 0% optimistic
    sensitivity toggles.
    """

    SHUMWAY_DISTRESS_CODES: frozenset[int] = frozenset(
        {500, 520, *range(551, 575), 580, 584}
    )
    ACTIVE_CODE_THRESHOLD: int = 200

    DEFAULT_DISTRESS_RET: float = -0.30
    NASDAQ_DISTRESS_RET: float = -0.55
    UNRESOLVED_BASELINE_RET: float = 0.0
    PESSIMISTIC_RET: float = -1.0
    OPTIMISTIC_RET: float = 0.0
    NASDAQ_EXCH_CODE: int = 3
    NYSE_AMEX_EXCH_CODES: frozenset[int] = frozenset({1, 2})

    _SENSITIVITY_ALIASES: dict[str, str] = {
        "shumway": "shumway",
        "baseline": "shumway",
        "pessimistic": "pessimistic",
        "-100%": "pessimistic",
        "-100": "pessimistic",
        "optimistic": "optimistic",
        "0%": "optimistic",
        "0": "optimistic",
    }

    AUDIT_COLUMNS: tuple[str, ...] = (
        "permno",
        "dlstdt",
        "dlstcd",
        "exchcd",
        "raw_dlret",
        "imputed_dlret",
        "delist_status",
        "is_unresolved",
        "reason",
    )

    def __init__(
        self,
        df_dsf: Optional[pd.DataFrame] = None,
        df_dsedelist: Optional[pd.DataFrame] = None,
        df_stocknames: Optional[pd.DataFrame] = None,
        exchange_sensitive: bool = True,
        sensitivity: str = "shumway",
        distress_ret_default: float = DEFAULT_DISTRESS_RET,
        distress_ret_nasdaq: float = NASDAQ_DISTRESS_RET,
    ) -> None:
        """Initialize the CRSP delisting adjuster.

        Args:
            df_dsf: Optional CRSP Daily Stock File DataFrame with ['permno', 'date', 'ret'].
            df_dsedelist: Optional CRSP Delistings DataFrame with
                ['permno', 'dlstdt', 'dlstcd', 'dlret'].
            df_stocknames: Optional CRSP metadata DataFrame with ['permno', 'exchcd']
                and optionally ['namedt', 'nameenddt'] for exchange-sensitive lookup.
            exchange_sensitive: If True (default), uses exchange-specific Shumway distress
                imputation (-0.55 for NASDAQ exchcd=3; -0.30 for NYSE/AMEX exchcd in {1, 2}).
            sensitivity: Missing DLRET sensitivity mode: 'shumway' (baseline),
                'pessimistic' (-100%), or 'optimistic' (0%).
            distress_ret_default: Imputed return for NYSE/AMEX missing Shumway distress
                returns (default: -0.30).
            distress_ret_nasdaq: Imputed return for NASDAQ missing Shumway distress
                returns when exchange_sensitive=True (default: -0.55).
        """
        self.df_dsf = df_dsf.copy() if df_dsf is not None else None
        self.df_dsedelist = df_dsedelist.copy() if df_dsedelist is not None else None
        self.df_stocknames = df_stocknames.copy() if df_stocknames is not None else None
        self.exchange_sensitive = bool(exchange_sensitive)
        self.sensitivity = self._normalize_sensitivity(sensitivity)
        self.distress_ret_default = float(distress_ret_default)
        self.distress_ret_nasdaq = float(distress_ret_nasdaq)

        self.audit_log_: pd.DataFrame = pd.DataFrame(columns=list(self.AUDIT_COLUMNS))
        self.unresolved_audit_log_: pd.DataFrame = pd.DataFrame(columns=list(self.AUDIT_COLUMNS))

    @classmethod
    def _normalize_sensitivity(cls, sensitivity: str) -> str:
        key = str(sensitivity).strip().lower()
        if key not in cls._SENSITIVITY_ALIASES:
            raise ValueError(
                f"sensitivity must be one of ('shumway', 'pessimistic', 'optimistic', '-100%', '0%'); "
                f"got '{sensitivity}'."
            )
        return cls._SENSITIVITY_ALIASES[key]

    @staticmethod
    def _validate_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
        """Raise ValueError if any required columns are missing from DataFrame."""
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {sorted(missing)}")

    @staticmethod
    def _compound_returns(base_ret: pd.Series, dl_ret: pd.Series) -> pd.Series:
        """Compound daily returns with delisting returns vectorially.

        Rules:
            - Both valid: (1 + r) * (1 + dlret) - 1
            - Daily return NaN, dlret valid: dlret
            - Otherwise: retain daily return
        """
        both_valid = base_ret.notna() & dl_ret.notna()
        only_dlret = base_ret.isna() & dl_ret.notna()

        adjusted = base_ret.copy()
        adjusted.loc[both_valid] = (
            (1.0 + base_ret.loc[both_valid]) * (1.0 + dl_ret.loc[both_valid]) - 1.0
        )
        adjusted.loc[only_dlret] = dl_ret.loc[only_dlret]
        return adjusted

    @staticmethod
    def _attach_exchange_codes(
        df_delist: pd.DataFrame,
        df_stocknames: Optional[pd.DataFrame],
    ) -> pd.Series:
        """Resolve point-in-time exchange codes (exchcd) for delisting events."""
        existing = (
            pd.to_numeric(df_delist["exchcd"], errors="coerce").astype("float64")
            if "exchcd" in df_delist.columns
            else pd.Series(np.nan, index=df_delist.index, dtype="float64")
        )
        if df_stocknames is None or df_stocknames.empty or df_delist.empty:
            return existing

        CRSPDelistingAdjuster._validate_columns(
            df_stocknames, {"permno", "exchcd"}, "df_stocknames"
        )
        names = df_stocknames.dropna(subset=["permno"]).copy()
        names["permno"] = pd.to_numeric(names["permno"], errors="coerce")
        names = names.dropna(subset=["permno"]).copy()
        names["permno"] = names["permno"].astype("int64")
        names["exchcd"] = pd.to_numeric(names["exchcd"], errors="coerce").astype("float64")

        if "namedt" in names.columns:
            names["namedt"] = pd.to_datetime(names["namedt"]).astype("datetime64[ns]")
            names = names.dropna(subset=["namedt"])
            sort_cols = ["namedt", "nameenddt"] if "nameenddt" in names.columns else ["namedt"]
            if "nameenddt" in names.columns:
                names["nameenddt"] = pd.to_datetime(names["nameenddt"]).astype("datetime64[ns]")
            names = (
                names.sort_values(sort_cols, kind="mergesort")
                .drop_duplicates(subset=["permno", "namedt"], keep="last")
            )

            left = pd.DataFrame(
                {
                    "_orig_idx": df_delist.index,
                    "permno": df_delist["permno"].values,
                    "dlstdt": df_delist["dlstdt"].values,
                }
            ).sort_values(["dlstdt", "permno"], kind="mergesort")

            # Backward asof match on namedt <= dlstdt so post-trading settlements
            # still resolve to the security's final listing exchange.
            matched = pd.merge_asof(
                left,
                names[["permno", "namedt", "exchcd"]],
                left_on="dlstdt",
                right_on="namedt",
                by="permno",
                direction="backward",
            )
            looked_up = (
                matched.set_index("_orig_idx")["exchcd"]
                .reindex(df_delist.index)
                .astype("float64")
            )
        else:
            exch_map = (
                names.sort_values(["permno"], kind="mergesort")
                .drop_duplicates(subset=["permno"], keep="last")
                .set_index("permno")["exchcd"]
            )
            looked_up = df_delist["permno"].map(exch_map).astype("float64")

        return existing.fillna(looked_up)

    def get_delisting_audit_log(self) -> pd.DataFrame:
        """Return a copy of the full delisting audit log from the last run."""
        return self.audit_log_.copy()

    def get_unresolved_audit_log(self) -> pd.DataFrame:
        """Return a copy of the UNRESOLVED missing-DLRET audit log from the last run."""
        return self.unresolved_audit_log_.copy()

    def clean_delisting_returns(
        self,
        df_dsedelist: Optional[pd.DataFrame] = None,
        df_stocknames: Optional[pd.DataFrame] = None,
        exchange_sensitive: Optional[bool] = None,
        sensitivity: Optional[str] = None,
    ) -> pd.DataFrame:
        """Deduplicate, audit, and impute missing CRSP delisting returns.

        Rules for actual delisting events (dlstcd >= 200):
            - Observed dlret: retained unchanged (delist_status = 'OBSERVED').
            - Missing dlret in 'shumway' mode:
                - dlstcd in {500, 520, 551-574, 580, 584}:
                    - exchange_sensitive=True: -0.30 for NYSE/AMEX (exchcd in {1, 2}),
                      -0.55 for NASDAQ (exchcd == 3). Unknown/other exchcd is flagged
                      UNRESOLVED and set to 0.0.
                    - exchange_sensitive=False: -0.30.
                - All other dlstcd >= 200 (incl. mergers 200-299 and other 500-series):
                    flagged as UNRESOLVED in the audit log and set to 0.0 in the
                    baseline numeric series so compounding does not propagate NaNs.
            - Missing dlret in 'pessimistic' mode: set to -1.0 (-100%), while still
              recording non-Shumway missing events as is_unresolved=True in the audit log.
            - Missing dlret in 'optimistic' mode: set to 0.0 (0%), while still recording
              non-Shumway missing events as is_unresolved=True in the audit log.
            - Active placeholders (dlstcd < 200): left unchanged.
        """
        raw_delist = df_dsedelist if df_dsedelist is not None else self.df_dsedelist
        if raw_delist is None:
            raise ValueError(
                "df_dsedelist must be provided either at initialization or to clean_delisting_returns()."
            )

        self._validate_columns(
            raw_delist, {"permno", "dlstdt", "dlstcd", "dlret"}, "df_dsedelist"
        )
        stocknames = df_stocknames if df_stocknames is not None else self.df_stocknames
        use_exchange = self.exchange_sensitive if exchange_sensitive is None else bool(exchange_sensitive)
        eff_sensitivity = (
            self.sensitivity if sensitivity is None else self._normalize_sensitivity(sensitivity)
        )

        df = raw_delist.copy()
        if df.empty:
            df["permno"] = pd.Series(dtype="int64")
            df["dlstdt"] = pd.Series(dtype="datetime64[ns]")
            df["dlstcd"] = pd.Series(dtype="float64")
            df["dlret"] = pd.Series(dtype="float64")
            df["dlret_imputed"] = pd.Series(dtype="bool")
            df["is_unresolved"] = pd.Series(dtype="bool")
            df["delist_status"] = pd.Series(dtype="object")
            self.audit_log_ = pd.DataFrame(columns=list(self.AUDIT_COLUMNS))
            self.unresolved_audit_log_ = pd.DataFrame(columns=list(self.AUDIT_COLUMNS))
            return df

        df = df.dropna(subset=["permno", "dlstdt"]).copy()
        df["permno"] = pd.to_numeric(df["permno"], errors="coerce")
        df = df.dropna(subset=["permno"]).copy()
        df["permno"] = df["permno"].astype("int64")
        df["dlstdt"] = pd.to_datetime(df["dlstdt"]).astype("datetime64[ns]")
        df["dlstcd"] = pd.to_numeric(df["dlstcd"], errors="coerce").astype("float64")
        df["dlret"] = pd.to_numeric(df["dlret"], errors="coerce").astype("float64")
        if "dlretx" in df.columns:
            df["dlretx"] = pd.to_numeric(df["dlretx"], errors="coerce").astype("float64")

        # Deduplicate duplicate (permno, dlstdt) entries deterministically
        df["_has_dlret"] = df["dlret"].notna()
        df["_is_delist_code"] = df["dlstcd"].fillna(-1) >= self.ACTIVE_CODE_THRESHOLD
        df = (
            df.sort_values(
                ["permno", "dlstdt", "_is_delist_code", "_has_dlret", "dlstcd"],
                kind="mergesort",
            )
            .drop_duplicates(subset=["permno", "dlstdt"], keep="last")
            .drop(columns=["_has_dlret", "_is_delist_code"])
            .reset_index(drop=True)
        )

        exchcd = self._attach_exchange_codes(df, stocknames)
        is_actual_delist = df["dlstcd"].notna() & (df["dlstcd"] >= self.ACTIVE_CODE_THRESHOLD)
        is_shumway_code = df["dlstcd"].isin(self.SHUMWAY_DISTRESS_CODES)
        raw_dlret = df["dlret"].copy()
        missing_dlret = raw_dlret.isna()

        is_nyse_amex = exchcd.isin(self.NYSE_AMEX_EXCH_CODES)
        is_nasdaq = exchcd == self.NASDAQ_EXCH_CODE
        has_valid_exch = is_nyse_amex | is_nasdaq

        statuses = np.full(len(df), "PLACEHOLDER", dtype=object)
        reasons = np.full(len(df), "", dtype=object)
        is_unresolved = np.zeros(len(df), dtype=bool)
        was_imputed = np.zeros(len(df), dtype=bool)
        filled_dlret = raw_dlret.to_numpy(dtype="float64").copy()

        observed_mask = is_actual_delist & (~missing_dlret)
        statuses[observed_mask.to_numpy()] = "OBSERVED"

        missing_actual = is_actual_delist & missing_dlret
        if eff_sensitivity == "shumway":
            if use_exchange:
                shumway_nyse = missing_actual & is_shumway_code & is_nyse_amex
                shumway_nasdaq = missing_actual & is_shumway_code & is_nasdaq
                shumway_no_exch = missing_actual & is_shumway_code & (~has_valid_exch)
                non_shumway = missing_actual & (~is_shumway_code)

                filled_dlret[shumway_nyse.to_numpy()] = self.distress_ret_default
                statuses[shumway_nyse.to_numpy()] = "SHUMWAY_IMPUTED"
                reasons[shumway_nyse.to_numpy()] = "shumway_nyse_amex"
                was_imputed[shumway_nyse.to_numpy()] = True

                filled_dlret[shumway_nasdaq.to_numpy()] = self.distress_ret_nasdaq
                statuses[shumway_nasdaq.to_numpy()] = "SHUMWAY_IMPUTED"
                reasons[shumway_nasdaq.to_numpy()] = "shumway_nasdaq"
                was_imputed[shumway_nasdaq.to_numpy()] = True

                filled_dlret[shumway_no_exch.to_numpy()] = self.UNRESOLVED_BASELINE_RET
                statuses[shumway_no_exch.to_numpy()] = "UNRESOLVED"
                reasons[shumway_no_exch.to_numpy()] = "missing_exchcd_for_shumway"
                is_unresolved[shumway_no_exch.to_numpy()] = True
                was_imputed[shumway_no_exch.to_numpy()] = True

                filled_dlret[non_shumway.to_numpy()] = self.UNRESOLVED_BASELINE_RET
                statuses[non_shumway.to_numpy()] = "UNRESOLVED"
                reasons[non_shumway.to_numpy()] = "missing_dlret_non_shumway_code"
                is_unresolved[non_shumway.to_numpy()] = True
                was_imputed[non_shumway.to_numpy()] = True
            else:
                shumway_flat = missing_actual & is_shumway_code
                non_shumway = missing_actual & (~is_shumway_code)

                filled_dlret[shumway_flat.to_numpy()] = self.distress_ret_default
                statuses[shumway_flat.to_numpy()] = "SHUMWAY_IMPUTED"
                reasons[shumway_flat.to_numpy()] = "shumway_flat"
                was_imputed[shumway_flat.to_numpy()] = True

                filled_dlret[non_shumway.to_numpy()] = self.UNRESOLVED_BASELINE_RET
                statuses[non_shumway.to_numpy()] = "UNRESOLVED"
                reasons[non_shumway.to_numpy()] = "missing_dlret_non_shumway_code"
                is_unresolved[non_shumway.to_numpy()] = True
                was_imputed[non_shumway.to_numpy()] = True
        else:
            override_val = (
                self.PESSIMISTIC_RET
                if eff_sensitivity == "pessimistic"
                else self.OPTIMISTIC_RET
            )
            override_status = (
                "PESSIMISTIC_IMPUTED"
                if eff_sensitivity == "pessimistic"
                else "OPTIMISTIC_IMPUTED"
            )
            missing_arr = missing_actual.to_numpy()
            filled_dlret[missing_arr] = override_val
            statuses[missing_arr] = override_status
            reasons[missing_arr] = f"sensitivity_{eff_sensitivity}"
            was_imputed[missing_arr] = True

            # Retain UNRESOLVED classification on non-Shumway (or unmapped exchange) rows
            unresolved_mask = missing_actual & (
                (~is_shumway_code) | (use_exchange & is_shumway_code & (~has_valid_exch))
            )
            is_unresolved[unresolved_mask.to_numpy()] = True

        prior_imputed = (
            df["dlret_imputed"].astype("bool")
            if "dlret_imputed" in df.columns
            else pd.Series(False, index=df.index, dtype="bool")
        )
        df["dlret"] = pd.Series(filled_dlret, index=df.index, dtype="float64")
        df["dlret_imputed"] = prior_imputed | pd.Series(was_imputed, index=df.index, dtype="bool")
        df["is_unresolved"] = pd.Series(is_unresolved, index=df.index, dtype="bool")
        df["delist_status"] = pd.Series(statuses, index=df.index, dtype="object")

        if "dlretx" in df.columns:
            dlretx_missing = df["dlretx"].isna() & is_actual_delist
            df.loc[dlretx_missing, "dlretx"] = df.loc[dlretx_missing, "dlret"]

        audit_df = pd.DataFrame(
            {
                "permno": df["permno"],
                "dlstdt": df["dlstdt"],
                "dlstcd": df["dlstcd"],
                "exchcd": exchcd,
                "raw_dlret": raw_dlret,
                "imputed_dlret": df["dlret"],
                "delist_status": df["delist_status"],
                "is_unresolved": df["is_unresolved"],
                "reason": pd.Series(reasons, index=df.index, dtype="object"),
            }
        )
        self.audit_log_ = audit_df.loc[is_actual_delist].reset_index(drop=True)
        self.unresolved_audit_log_ = audit_df.loc[df["is_unresolved"]].reset_index(drop=True)

        return df

    def apply_delisting_returns(
        self,
        df_dsf: Optional[pd.DataFrame] = None,
        df_dsedelist: Optional[pd.DataFrame] = None,
        df_stocknames: Optional[pd.DataFrame] = None,
        exchange_sensitive: Optional[bool] = None,
        sensitivity: Optional[str] = None,
        include_retx: bool = True,
    ) -> pd.DataFrame:
        """Merge cleaned delisting returns onto CRSP daily stock data.

        Aligns off-market or post-trading delisting dates onto each security's last
        recorded trading date <= dlstdt in df_dsf, computes compounded 'ret_adj',
        and flags delisting dates with 'is_delisting_day', 'dlret_imputed',
        'is_unresolved', and 'delist_status'.
        """
        raw_dsf = df_dsf if df_dsf is not None else self.df_dsf
        raw_delist = df_dsedelist if df_dsedelist is not None else self.df_dsedelist
        if raw_dsf is None:
            raise ValueError(
                "df_dsf must be provided either at initialization or to apply_delisting_returns()."
            )
        if raw_delist is None:
            raise ValueError(
                "df_dsedelist must be provided either at initialization or to apply_delisting_returns()."
            )

        self._validate_columns(raw_dsf, {"permno", "date", "ret"}, "df_dsf")

        dsf_out = raw_dsf.copy()
        compute_retx = include_retx and ("retx" in dsf_out.columns) and ("dlretx" in raw_delist.columns)

        stale_cols = [
            "dlstdt",
            "dlstcd",
            "dlret",
            "is_delisting_day",
            "dlret_imputed",
            "is_unresolved",
            "delist_status",
            "ret_adj",
        ]
        if compute_retx:
            stale_cols.extend(["dlretx", "retx_adj"])
        existing_stale = [c for c in stale_cols if c in dsf_out.columns]
        if existing_stale:
            dsf_out = dsf_out.drop(columns=existing_stale)

        if dsf_out.empty:
            dsf_out["permno"] = pd.Series(dtype="int64")
            dsf_out["date"] = pd.Series(dtype="datetime64[ns]")
            dsf_out["ret"] = pd.Series(dtype="float64")
            dsf_out["dlstdt"] = pd.Series(dtype="datetime64[ns]")
            dsf_out["dlstcd"] = pd.Series(dtype="float64")
            dsf_out["dlret"] = pd.Series(dtype="float64")
            dsf_out["is_delisting_day"] = pd.Series(dtype="bool")
            dsf_out["dlret_imputed"] = pd.Series(dtype="bool")
            dsf_out["is_unresolved"] = pd.Series(dtype="bool")
            dsf_out["delist_status"] = pd.Series(dtype="object")
            dsf_out["ret_adj"] = pd.Series(dtype="float64")
            if compute_retx:
                dsf_out["dlretx"] = pd.Series(dtype="float64")
                dsf_out["retx_adj"] = pd.Series(dtype="float64")
            self.clean_delisting_returns(
                raw_delist,
                df_stocknames=df_stocknames,
                exchange_sensitive=exchange_sensitive,
                sensitivity=sensitivity,
            )
            return dsf_out

        dsf_out["permno"] = pd.to_numeric(dsf_out["permno"], errors="coerce")
        dsf_out = dsf_out.dropna(subset=["permno", "date"]).copy()
        dsf_out["permno"] = dsf_out["permno"].astype("int64")
        dsf_out["date"] = pd.to_datetime(dsf_out["date"]).astype("datetime64[ns]")
        dsf_out["ret"] = pd.to_numeric(dsf_out["ret"], errors="coerce").astype("float64")
        if "retx" in dsf_out.columns:
            dsf_out["retx"] = pd.to_numeric(dsf_out["retx"], errors="coerce").astype("float64")

        if dsf_out.duplicated(subset=["permno", "date"]).any():
            dsf_out["_has_ret"] = dsf_out["ret"].notna()
            dsf_out = (
                dsf_out.sort_values(["permno", "date", "_has_ret"], kind="mergesort")
                .drop_duplicates(subset=["permno", "date"], keep="last")
                .drop(columns=["_has_ret"])
            )

        cleaned_delist = self.clean_delisting_returns(
            raw_delist,
            df_stocknames=df_stocknames,
            exchange_sensitive=exchange_sensitive,
            sensitivity=sensitivity,
        )

        is_actual_delist = cleaned_delist["dlstcd"].isna() | (
            cleaned_delist["dlstcd"] >= self.ACTIVE_CODE_THRESHOLD
        )
        delist_events = cleaned_delist[is_actual_delist].copy()

        def _attach_empty_delist_cols(frame: pd.DataFrame) -> pd.DataFrame:
            frame["dlstdt"] = pd.NaT
            frame["dlstcd"] = np.nan
            frame["dlret"] = np.nan
            frame["is_delisting_day"] = False
            frame["dlret_imputed"] = False
            frame["is_unresolved"] = False
            frame["delist_status"] = ""
            frame["ret_adj"] = frame["ret"]
            if compute_retx:
                frame["dlretx"] = np.nan
                frame["retx_adj"] = frame["retx"]
            return frame

        if delist_events.empty:
            return _attach_empty_delist_cols(dsf_out)

        dsf_dates = (
            dsf_out[["permno", "date"]]
            .drop_duplicates()
            .sort_values(["date", "permno"], kind="mergesort")
        )
        delist_sorted = delist_events.sort_values(["dlstdt", "permno"], kind="mergesort")

        aligned = pd.merge_asof(
            delist_sorted,
            dsf_dates,
            left_on="dlstdt",
            right_on="date",
            by="permno",
            direction="backward",
        )
        aligned = aligned.dropna(subset=["date"]).copy()

        if aligned.empty:
            return _attach_empty_delist_cols(dsf_out)

        aligned["_has_dlret"] = aligned["dlret"].notna()
        aligned = (
            aligned.sort_values(
                ["permno", "date", "_has_dlret", "dlstdt"], kind="mergesort"
            )
            .drop_duplicates(subset=["permno", "date"], keep="last")
            .drop(columns=["_has_dlret"])
        )

        merge_cols = [
            "permno",
            "date",
            "dlstdt",
            "dlstcd",
            "dlret",
            "dlret_imputed",
            "is_unresolved",
            "delist_status",
        ]
        if compute_retx:
            merge_cols.append("dlretx")

        dsf_out = dsf_out.merge(aligned[merge_cols], on=["permno", "date"], how="left")
        dsf_out["is_delisting_day"] = dsf_out["dlstdt"].notna()
        dsf_out["dlret_imputed"] = dsf_out["dlret_imputed"].fillna(False).astype("bool")
        dsf_out["is_unresolved"] = dsf_out["is_unresolved"].fillna(False).astype("bool")
        dsf_out["delist_status"] = dsf_out["delist_status"].fillna("").astype("object")
        dsf_out["ret_adj"] = self._compound_returns(dsf_out["ret"], dsf_out["dlret"])
        if compute_retx:
            dsf_out["retx_adj"] = self._compound_returns(dsf_out["retx"], dsf_out["dlretx"])

        return dsf_out
