"""Time-series suite for Anaram (Claude-owned module).

Weekly series (weeks start on Saturday, the Afghan work-week start) built from the archive, then:
  1. STL decomposition (annual seasonality; weekday effects vanish by weekly aggregation)
  2. PELT change-point detection
  3. Interrupted time series around 2021-08-15 with HAC standard errors (level + slope change), plus a
     difference-in-differences style comparison between two series
  4. Burst / anomaly detection on STL residuals (robust z-score)
  5. Coverage forecasts (Holt-Winters / damped trend) with rolling-origin backtests

Outputs: data/analysis/time_series/*.parquet|json + meta.json (see docs/task_analysis_split.md for the contract).
Counts are archived articles (or deduplicated events from the events layer), never raw publisher output.
"""
from __future__ import annotations

import datetime as dt
import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from anaram.config import DEFAULT_DATA_DIR

BREAK_DATE = pd.Timestamp("2021-08-15")
WEEK_FREQ = "W-FRI"  # weeks ending Friday => weeks start Saturday


# --------------------------------------------------------------------------- data
def _articles_sql(data_dir: Path) -> str:
    glob = str(data_dir / "articles" / "**" / "*.parquet")
    return (
        "SELECT article_id, outlet, try_cast(published_date_gregorian AS DATE) AS dt "
        f"FROM read_parquet('{glob}', union_by_name=true) "
        "QUALIFY ROW_NUMBER() OVER (PARTITION BY original_url ORDER BY wayback_timestamp ASC) = 1 "
        "AND ROW_NUMBER() OVER (PARTITION BY content_hash ORDER BY wayback_timestamp ASC) = 1"
    )


def load_articles(data_dir: Path = DEFAULT_DATA_DIR, start: str = "2014-01-01") -> pd.DataFrame:
    con = duckdb.connect()
    df = con.execute(
        f"WITH a AS ({_articles_sql(data_dir)}) SELECT article_id, outlet, dt FROM a WHERE dt >= DATE '{start}'"
    ).df()
    df["dt"] = pd.to_datetime(df["dt"])
    return df


def to_weekly(dates: pd.Series, weights: Optional[pd.Series] = None, start: Optional[str] = None, end: Optional[str] = None) -> pd.Series:
    """Weekly counts (or weighted sums) indexed by week-ending Friday, zero-filled between start and end."""
    s = pd.Series(1.0 if weights is None else weights.values, index=pd.to_datetime(dates.values))
    w = s.resample(WEEK_FREQ).sum()
    lo = pd.Timestamp(start) if start else w.index.min()
    hi = pd.Timestamp(end) if end else w.index.max()
    idx = pd.date_range(lo, hi, freq=WEEK_FREQ)
    return w.reindex(idx, fill_value=0.0).astype(float)


def share_series(numer: pd.Series, denom: pd.Series, min_denom: float = 20.0) -> pd.Series:
    """numer/denom with weeks of tiny denominators set to NaN then interpolated (avoids noisy 0/3 weeks)."""
    out = numer / denom.where(denom >= min_denom)
    return out.interpolate(limit_direction="both")


# --------------------------------------------------------------------------- decomposition
def stl_decompose(series: pd.Series, period: int = 52, robust: bool = True) -> pd.DataFrame:
    from statsmodels.tsa.seasonal import STL

    s = series.astype(float)
    if len(s) < 2 * period + 2:
        return pd.DataFrame({"trend": s.rolling(9, center=True, min_periods=1).mean(), "seasonal": 0.0, "resid": s - s.rolling(9, center=True, min_periods=1).mean()}, index=s.index)
    res = STL(s, period=period, robust=robust).fit()
    return pd.DataFrame({"trend": res.trend, "seasonal": res.seasonal, "resid": res.resid}, index=s.index)


# --------------------------------------------------------------------------- change points
def pelt_change_points(series: pd.Series, penalty: Optional[float] = None, min_size: int = 8, model: str = "l2") -> List[pd.Timestamp]:
    """PELT change points on the (deseasonalised) series. Penalty defaults to 3*sigma^2*log(n) (BIC-like)."""
    import ruptures as rpt

    x = series.astype(float).values.reshape(-1, 1)
    n = len(x)
    if n < 2 * min_size:
        return []
    sigma2 = float(np.var(np.diff(x[:, 0])) / 2.0) or 1e-9  # noise variance estimate robust to level shifts
    pen = penalty if penalty is not None else 3.0 * sigma2 * np.log(n)
    algo = rpt.Pelt(model=model, min_size=min_size, jump=1).fit(x)
    bkps = algo.predict(pen=pen)
    return [series.index[b - 1] for b in bkps[:-1] if 0 < b < n]


# --------------------------------------------------------------------------- interrupted time series
def interrupted_time_series(series: pd.Series, break_date: pd.Timestamp = BREAK_DATE, hac_lags: int = 8, window_weeks: Optional[int] = None) -> Dict[str, Any]:
    """Segmented regression y = a + b*t + c*post + d*(t - t0)*post with Newey-West (HAC) errors.

    c = immediate level change at the break, d = slope change per week. Annual seasonality is removed with STL first when
    at least two years of data exist. Returns estimates, 95% CI, p-values and the fitted counterfactual path.
    """
    import statsmodels.api as sm

    s = series.astype(float)
    if window_weeks:
        t0_idx = int(np.searchsorted(s.index, break_date))
        s = s.iloc[max(0, t0_idx - window_weeks): t0_idx + window_weeks]
    deseason = s - stl_decompose(s)["seasonal"] if len(s) >= 106 else s
    t = np.arange(len(deseason), dtype=float)
    post = (deseason.index >= break_date).astype(float)
    t0 = float(np.searchsorted(deseason.index, break_date))
    X = np.column_stack([np.ones_like(t), t, post, (t - t0) * post])
    if post.sum() < 4 or (1 - post).sum() < 4:
        raise ValueError("not enough observations on both sides of the break")
    fit = sm.OLS(deseason.values, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    ci = fit.conf_int()
    cf = X.copy()
    cf[:, 2] = 0.0
    cf[:, 3] = 0.0
    return {
        "break_date": str(break_date.date()),
        "n_pre": int((1 - post).sum()),
        "n_post": int(post.sum()),
        "pre_mean": float(deseason[post == 0].mean()),
        "post_mean": float(deseason[post == 1].mean()),
        "level_change": float(fit.params[2]),
        "level_change_ci95": [float(ci[2][0]), float(ci[2][1])],
        "level_change_p": float(fit.pvalues[2]),
        "slope_change_per_week": float(fit.params[3]),
        "slope_change_ci95": [float(ci[3][0]), float(ci[3][1])],
        "slope_change_p": float(fit.pvalues[3]),
        "pre_slope_per_week": float(fit.params[1]),
        "r2": float(fit.rsquared),
        "fitted": pd.Series(fit.predict(X), index=deseason.index),
        "counterfactual": pd.Series(np.einsum("ij,j->i", cf, np.asarray(fit.params)), index=deseason.index),
    }


def difference_its(treated: pd.Series, control: pd.Series, break_date: pd.Timestamp = BREAK_DATE, **kw: Any) -> Dict[str, Any]:
    """ITS on (treated - control): isolates a change specific to `treated` from changes shared by both series."""
    idx = treated.index.intersection(control.index)
    return interrupted_time_series((treated.loc[idx] - control.loc[idx]), break_date=break_date, **kw)


# --------------------------------------------------------------------------- bursts
def detect_bursts(series: pd.Series, z_threshold: float = 3.5, min_weeks_between: int = 2) -> pd.DataFrame:
    """Weeks whose STL residual is an outlier (robust z via MAD). Adjacent weeks are merged into one burst."""
    dec = stl_decompose(series)
    resid = dec["resid"]
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med))) or 1e-9
    z = 0.6745 * (resid - med) / mad
    hits = z[z >= z_threshold]
    rows: List[Dict[str, Any]] = []
    cur: List[pd.Timestamp] = []
    for ts in hits.index:
        if cur and (ts - cur[-1]).days > 7 * min_weeks_between:
            rows.append(cur)
            cur = []
        cur.append(ts)
    if cur:
        rows.append(cur)
    out = []
    for grp in rows:
        peak = z.loc[grp].idxmax()
        out.append(
            {
                "start": grp[0].date().isoformat(),
                "end": grp[-1].date().isoformat(),
                "peak_week": peak.date().isoformat(),
                "peak_value": float(series.loc[peak]),
                "expected_value": float((dec["trend"] + dec["seasonal"]).loc[peak]),
                "peak_z": float(z.loc[peak]),
                "weeks": len(grp),
            }
        )
    return pd.DataFrame(out, columns=["start", "end", "peak_week", "peak_value", "expected_value", "peak_z", "weeks"])


# --------------------------------------------------------------------------- forecasting
def _fit_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        seasonal = "add" if len(train) >= 2 * 52 + 4 else None
        model = ExponentialSmoothing(train.clip(lower=0) + 1.0, trend="add", damped_trend=True, seasonal=seasonal, seasonal_periods=52 if seasonal else None, initialization_method="estimated")
        return np.asarray(model.fit(optimized=True).forecast(horizon)) - 1.0


def forecast_coverage(series: pd.Series, horizon: int = 8, n_origins: int = 12) -> Dict[str, Any]:
    """Coverage forecast (not an event prediction) with a rolling-origin backtest vs a seasonal-naive baseline."""
    s = series.astype(float)
    errs_model, errs_naive = [], []
    for k in range(n_origins):
        cut = len(s) - horizon - k * horizon
        if cut < 2 * 52 + 8:
            break
        train, test = s.iloc[:cut], s.iloc[cut: cut + horizon]
        pred = _fit_forecast(train, horizon)
        naive = train.iloc[-52: -52 + horizon].values if len(train) > 52 + horizon else np.repeat(train.iloc[-1], horizon)
        denom = (np.abs(test.values) + np.abs(pred)) / 2 + 1e-9
        errs_model.append(float(np.mean(np.abs(test.values - pred) / denom)))
        denom_n = (np.abs(test.values) + np.abs(naive)) / 2 + 1e-9
        errs_naive.append(float(np.mean(np.abs(test.values - naive) / denom_n)))
    use_naive = bool(errs_model and errs_naive and np.mean(errs_naive) < np.mean(errs_model))
    if use_naive:
        base = s.iloc[-52: -52 + horizon].values if len(s) > 52 + horizon else np.repeat(s.iloc[-1], horizon)
        level = float(s.iloc[-8:].mean() / max(1e-9, s.iloc[-60:-52].mean())) if len(s) > 60 else 1.0
        fc = base * float(np.clip(level, 0.5, 2.0))
    else:
        fc = _fit_forecast(s, horizon)
    idx = pd.date_range(s.index[-1] + pd.Timedelta(days=7), periods=horizon, freq=WEEK_FREQ)
    resid_sd = float(np.std(s.iloc[-52:] - s.iloc[-52:].rolling(4, min_periods=1).mean())) if len(s) >= 52 else float(s.std())
    return {
        "forecast": pd.DataFrame({"week_end": idx, "forecast": np.maximum(fc, 0), "lo80": np.maximum(fc - 1.28 * resid_sd, 0), "hi80": fc + 1.28 * resid_sd}),
        "smape_model": float(np.mean(errs_model)) if errs_model else None,
        "smape_seasonal_naive": float(np.mean(errs_naive)) if errs_naive else None,
        "n_backtests": len(errs_model),
        "method_used": "seasonal_naive_level_adjusted" if use_naive else "holt_winters_damped",
        "label": "coverage forecast (expected number of archived articles), not a prediction of events",
    }


# --------------------------------------------------------------------------- suite runner
def _topic_names(data_dir: Path) -> Dict[int, str]:
    p = data_dir / "nlp" / "topics_summary.json"
    if not p.exists():
        return {}
    topics = json.loads(p.read_text(encoding="utf-8")).get("topics", [])
    out: Dict[int, str] = {}
    for t in topics:
        tid = t.get("topic_id", t.get("id"))
        if tid is not None:
            out[int(tid)] = str(t.get("label_en") or t.get("name_en") or t.get("label") or t.get("name") or f"topic_{tid}")
    return out


def run_time_series_suite(data_dir: Path = DEFAULT_DATA_DIR, top_topics: int = 10, out_name: str = "time_series") -> Dict[str, Any]:
    out_dir = data_dir / "analysis" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    arts = load_articles(data_dir)
    end = arts["dt"].max()
    end = end - pd.Timedelta(days=(end.weekday() - 4) % 7)  # last complete Sat–Fri week (a partial final week would read as a collapse)
    arts = arts[arts["dt"] <= end]
    start = pd.Timestamp("2014-01-04")
    total_w = to_weekly(arts["dt"], start=str(start.date()), end=str(end.date()))
    result_rows: List[Dict[str, Any]] = []
    cp_rows: List[Dict[str, Any]] = []
    its_rows: List[Dict[str, Any]] = []
    burst_frames: List[pd.DataFrame] = []
    fc_frames: List[pd.DataFrame] = []

    def analyse(name: str, kind: str, s: pd.Series, forecast: bool = False) -> None:
        dec = stl_decompose(s)
        for cp in pelt_change_points(dec["trend"] + dec["resid"]):
            cp_rows.append({"series": name, "kind": kind, "change_point": cp.date().isoformat()})
        try:
            its = interrupted_time_series(s, window_weeks=156)
            its_rows.append({"series": name, "kind": kind, **{k: v for k, v in its.items() if not isinstance(v, pd.Series)}})
        except ValueError:
            pass
        b = detect_bursts(s) if kind != "volume" else pd.DataFrame()
        if len(b):
            b.insert(0, "series", name)
            b.insert(1, "kind", kind)
            burst_frames.append(b)
        if forecast:
            f = forecast_coverage(s)
            fdf = f["forecast"].copy()
            fdf.insert(0, "series", name)
            fc_frames.append(fdf)
            result_rows.append({"series": name, "method_used": f["method_used"], "smape_model": f["smape_model"], "smape_seasonal_naive": f["smape_seasonal_naive"], "n_backtests": f["n_backtests"]})

    # 1) volume per outlet group (raw weekly article counts)
    analyse("archive_volume_all", "volume", total_w)
    for outlet in ("hashte_subh", "etilaatroz"):
        analyse(f"volume_{outlet}", "volume", to_weekly(arts.loc[arts.outlet == outlet, "dt"], start=str(start.date()), end=str(end.date())))

    # 2) topic shares (weekly share of archived articles)
    tp = data_dir / "nlp" / "article_topics.parquet"
    if tp.exists():
        topics = pd.read_parquet(tp)[["article_id", "topic_id"]]
        m = arts.merge(topics, on="article_id", how="inner")
        names = _topic_names(data_dir)
        top_ids = m["topic_id"].value_counts().drop(labels=[-1], errors="ignore").head(top_topics).index.tolist()
        for tid in top_ids:
            num = to_weekly(m.loc[m.topic_id == tid, "dt"], start=str(start.date()), end=str(end.date()))
            analyse(f"topic_share:{names.get(int(tid), tid)}", "topic_share", share_series(num, total_w), forecast=True)

    # 3) deduplicated violent events per week (events layer from Antigravity)
    ev_path = data_dir / "analysis" / "events_casualties" / "events.parquet"
    if ev_path.exists():
        ev = pd.read_parquet(ev_path, columns=["first_date", "event_type", "province", "is_casualty_event", "killed_median"])
        ev["dt"] = pd.to_datetime(ev["first_date"], errors="coerce")
        ev = ev[(ev.dt >= start) & (ev.dt <= end)]
        violent = ev[ev.event_type.fillna("").str.contains("attack|explos|clash|bomb|violent|security|suicide|killing", case=False, regex=True)]
        ev_total = to_weekly(ev["dt"], start=str(start.date()), end=str(end.date()))
        analyse("events_violent_share", "events", share_series(to_weekly(violent["dt"], start=str(start.date()), end=str(end.date())), ev_total, min_denom=15.0), forecast=True)
        analyse("events_casualty_share", "events", share_series(to_weekly(ev.loc[ev.is_casualty_event.fillna(False), "dt"], start=str(start.date()), end=str(end.date())), ev_total, min_denom=15.0), forecast=True)
        # outlet-difference ITS for volume: Etilaatroz minus 8am (shared shocks cancel)
        e = to_weekly(arts.loc[arts.outlet == "etilaatroz", "dt"], start=str(start.date()), end=str(end.date()))
        h = to_weekly(arts.loc[arts.outlet == "hashte_subh", "dt"], start=str(start.date()), end=str(end.date()))
        d = difference_its(e, h, window_weeks=156)
        its_rows.append({"series": "volume_etilaatroz_minus_hashte_subh", "kind": "difference", **{k: v for k, v in d.items() if not isinstance(v, pd.Series)}})

    pd.DataFrame(cp_rows).to_parquet(out_dir / "change_points.parquet", index=False)
    pd.DataFrame(its_rows).to_parquet(out_dir / "aug2021_its.parquet", index=False)
    bursts = pd.concat(burst_frames, ignore_index=True) if burst_frames else pd.DataFrame()
    bursts.to_parquet(out_dir / "bursts.parquet", index=False)
    (pd.concat(fc_frames, ignore_index=True) if fc_frames else pd.DataFrame()).to_parquet(out_dir / "forecasts.parquet", index=False)
    pd.DataFrame(result_rows).to_parquet(out_dir / "forecast_backtests.parquet", index=False)

    its_df = pd.DataFrame(its_rows)
    sig = its_df[its_df["level_change_p"] < 0.01].copy() if len(its_df) else its_df
    summary = {
        "n_series": int(len(its_df)),
        "n_change_points": len(cp_rows),
        "n_bursts": int(len(bursts)),
        "aug2021_significant_level_changes": [
            {"series": r["series"], "level_change": round(r["level_change"], 4), "p": round(r["level_change_p"], 5), "pre_mean": round(r["pre_mean"], 4), "post_mean": round(r["post_mean"], 4)}
            for r in sig.sort_values("level_change_p").to_dict("records")[:12]
        ],
        "forecast_backtest_smape": result_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "name": out_name,
        "owner": "claude",
        "method": "Weekly series (Sat–Fri); STL(period=52, robust); PELT(l2, BIC-like penalty); segmented regression with HAC errors around 2021-08-15 (±156 weeks); robust-z bursts on STL residuals; Holt-Winters damped-trend forecasts with rolling-origin backtests vs seasonal-naive",
        "parameters": {"break_date": str(BREAK_DATE.date()), "its_window_weeks": 156, "burst_z": 3.5, "forecast_horizon_weeks": 8},
        "n_articles": int(len(arts)),
        "date_range": {"min": str(arts["dt"].min().date()), "max": str(end.date())},
        "outlets_covered": arts["outlet"].value_counts().to_dict(),
        "validation_status": "internal",
        "limits_note": "Volume series reflect how the archive was collected (December carries ~10.7% of yearly articles vs ~8% for other months), so forecasts and bursts use shares: topic share of weekly articles and violent/casualty share of deduplicated events. Topic shares use the learned topic model (unvalidated).",
        "generated_at": dt.datetime.utcnow().isoformat() + "Z",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_time_series_suite(), ensure_ascii=False, indent=2)[:4000])
