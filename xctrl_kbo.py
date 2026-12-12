"""
xCTRL (Ludwig, Brill & Wyner, 2025, arXiv:2508.19184) — KBO 구현

데이터: Hugging Face `slothman3878/kbo_playbyplay` (투구 단위 parquet, 2023~)
사용 컬럼: game_pk, game_date, inning, inning_topbot, pitcher, pitcher_name,
           pitch_type, stand, plate_x, plate_z

방법 (논문과 동일한 흐름)
  1) (투수, 시즌, 구종, 타자 좌우) 그룹마다 투구 위치에 GMM을 적합
     - 적합 시에만 1.5*IQR 규칙으로 이상치 제거
     - K = 1..6 중에서 선택 (--k-method)
         bic   : BIC가 가장 낮은 K (기본값). KBO처럼 그룹당 투구 수가 적을 때 더 안정적
         cv    : 5-fold 교차검증 로그우도가 가장 높은 K (논문 방식에 가까움)
         fixed : --k 로 지정한 K
     - 선택한 K로 전체(이상치 제거 후) 데이터에 다시 적합
  2) 각 투구마다 베이즈 정리로 목표별 사후확률 P(k | x) 계산
  3) 각 목표 중심까지의 유클리드 거리를 사후확률로 가중평균 -> 투구별 오차
  4) 그룹 내 투구별 오차의 평균 = xCTRL (인치, 낮을수록 제구가 좋음)
  5) (선택) 부트스트랩으로 중앙값과 90% 구간

사용 예:
  python xctrl_kbo.py --data data/v0 --out results_bic --k-method bic
  python xctrl_kbo.py --data data/v0 --out results_cv --k-method cv
  python xctrl_kbo.py --data data/v0 --out results_bic --starters-only --bootstrap 100
"""
from __future__ import annotations

import argparse
import glob
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore", category=RuntimeWarning)
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

K_RANGE = range(1, 7)


# ---------------------------------------------------------------- 데이터 준비
def load_data(path: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True)) \
        if os.path.isdir(path) else [path]
    if not files:
        raise FileNotFoundError(f"parquet 파일을 찾지 못했습니다: {path}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def to_inches(s: pd.Series) -> pd.Series:
    """plate_x/plate_z가 피트 단위(Statcast와 동일)면 인치로 변환."""
    # 홈플레이트 폭은 17인치(약 1.42피트). 값의 범위가 작으면 피트로 판단.
    return s * 12.0 if s.abs().quantile(0.99) < 10 else s


def prepare(df: pd.DataFrame, starters_only: bool) -> pd.DataFrame:
    df = df.copy()
    df["season"] = pd.to_datetime(df["game_date"]).dt.year
    df = df.dropna(subset=["plate_x", "plate_z", "pitch_type", "pitcher", "stand"])
    df = df[df["stand"].isin(["L", "R"])]

    if starters_only:
        # 각 경기, 각 공수(초/말)에서 첫 투구를 던진 투수 = 선발
        first = (df.sort_values(["game_pk", "inning"])
                   .groupby(["game_pk", "inning_topbot"])["pitcher"].first())
        starters = set(zip(first.index.get_level_values(0),
                           first.index.get_level_values(1), first.values))
        mask = [(g, t, p) in starters for g, t, p in
                zip(df["game_pk"], df["inning_topbot"], df["pitcher"])]
        df = df[mask]

    df["x_in"] = to_inches(df["plate_x"])
    df["z_in"] = to_inches(df["plate_z"])
    return df


# ---------------------------------------------------------------- 핵심 계산
def iqr_filter(X: np.ndarray) -> np.ndarray:
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    iqr = q3 - q1
    keep = np.all((X >= q1 - 1.5 * iqr) & (X <= q3 + 1.5 * iqr), axis=1)
    return X[keep]


def choose_k(X: np.ndarray, method: str = "cv", fixed_k: int = 1,
             seed: int = 0, n_folds: int = 5) -> tuple[int, dict]:
    """K 선택.
    cv   : 5-fold 교차검증 평균 로그우도 최대 (1회 분할보다 훨씬 안정적)
    bic  : BIC 최소
    fixed: 모든 그룹에 같은 K
    """
    if method == "fixed":
        return fixed_k, {}
    from sklearn.model_selection import KFold
    scores = {}
    for k in K_RANGE:
        if len(X) < k * 30:          # 성분당 데이터가 너무 적으면 중단
            break
        if method == "bic":
            g = GaussianMixture(k, covariance_type="full", n_init=3,
                                random_state=seed).fit(X)
            scores[k] = -g.bic(X)    # 클수록 좋게 부호 반전
        else:
            ll = []
            for tr, va in KFold(n_folds, shuffle=True, random_state=seed).split(X):
                g = GaussianMixture(k, covariance_type="full", n_init=3,
                                    random_state=seed).fit(X[tr])
                ll.append(g.score(X[va]))
            scores[k] = float(np.mean(ll))
    return max(scores, key=scores.get), scores


def fit_gmm(X_fit: np.ndarray, k: int, seed: int = 0) -> GaussianMixture:
    return GaussianMixture(k, covariance_type="full", n_init=5,
                           random_state=seed).fit(X_fit)


def pitch_errors(gmm: GaussianMixture, X: np.ndarray) -> np.ndarray:
    """투구별 오차 = Σ_k P(k|x) * ||x - μ_k||  (인치)."""
    post = gmm.predict_proba(X)                                   # (n, K)
    dist = np.linalg.norm(X[:, None, :] - gmm.means_[None], axis=2)  # (n, K)
    return (post * dist).sum(axis=1)


def xctrl_group(X: np.ndarray, n_boot: int = 0, seed: int = 0,
                k_method: str = "cv", fixed_k: int = 1) -> dict:
    X_fit = iqr_filter(X)
    k, scores = choose_k(X_fit, k_method, fixed_k, seed)
    gmm = fit_gmm(X_fit, k, seed)
    err = pitch_errors(gmm, X)       # 사후확률 계산은 모든 투구에 적용
    out = {"K": k, "xCTRL": err.mean(), "n": len(X),
           "k_score": scores.get(k), "targets": gmm.means_.round(1).tolist(),
           "weights": gmm.weights_.round(3).tolist()}
    if n_boot:
        rng = np.random.default_rng(seed)
        boots = []
        for b in range(n_boot):
            Xb = X[rng.integers(0, len(X), len(X))]
            gb = fit_gmm(iqr_filter(Xb), k, seed + b + 1)
            boots.append(pitch_errors(gb, Xb).mean())
        out.update(xCTRL_med=np.median(boots),
                   xCTRL_lo=np.percentile(boots, 5),
                   xCTRL_hi=np.percentile(boots, 95))
    return out, err


def run(df: pd.DataFrame, min_pitches: int, n_boot: int, pitch_types=None,
        k_method: str = "cv", fixed_k: int = 1):
    keys = ["pitcher", "pitcher_name", "season", "pitch_type", "stand"]
    if pitch_types:
        df = df[df["pitch_type"].isin(pitch_types)]
    rows, per_pitch = [], []
    groups = [(k, g) for k, g in df.groupby(keys) if len(g) >= min_pitches]
    print(f"분석 대상 그룹: {len(groups)}개 (그룹당 최소 {min_pitches}구)")
    for i, (key, g) in enumerate(groups, 1):
        X = g[["x_in", "z_in"]].to_numpy()
        res, err = xctrl_group(X, n_boot, k_method=k_method, fixed_k=fixed_k)
        rows.append(dict(zip(keys, key), **res))
        per_pitch.append(pd.Series(err, index=g.index, name="exec_error_in"))
        if i % 25 == 0 or i == len(groups):
            print(f"  {i}/{len(groups)} 완료")
    summary = pd.DataFrame(rows).sort_values(["season", "pitch_type", "xCTRL"])
    errs = pd.concat(per_pitch) if per_pitch else pd.Series(dtype=float)
    return summary, errs


def season_level(summary: pd.DataFrame) -> pd.DataFrame:
    """좌/우 타자 그룹을 투구 수로 가중평균해 (투수, 시즌, 구종) 단위로 합침."""
    def agg(g):
        return pd.Series({"xCTRL": np.average(g["xCTRL"], weights=g["n"]),
                          "n": g["n"].sum()})
    return (summary.groupby(["pitcher", "pitcher_name", "season", "pitch_type"])
                   .apply(agg).reset_index()
                   .sort_values(["season", "pitch_type", "xCTRL"]))


# ---------------------------------------------------------------- 시각화
def plot_group(df, summary, pitcher_name, season, pitch_type, stand, path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, Rectangle
    plt.rcParams["font.family"] = ["AppleGothic", "Malgun Gothic", "NanumGothic",
                                   "Noto Sans CJK KR", "DejaVu Sans"]
    g = df[(df.pitcher_name == pitcher_name) & (df.season == season) &
           (df.pitch_type == pitch_type) & (df.stand == stand)]
    X = g[["x_in", "z_in"]].to_numpy()
    X_fit = iqr_filter(X)
    k = int(summary.query("pitcher_name == @pitcher_name and season == @season and "
                          "pitch_type == @pitch_type and stand == @stand")["K"].iloc[0])
    gmm = fit_gmm(X_fit, k)
    err = pitch_errors(gmm, X)

    fig, ax = plt.subplots(figsize=(6, 7))
    sc = ax.scatter(X[:, 0], X[:, 1], c=err, cmap="viridis_r", s=10, alpha=.7)
    for m, c in zip(gmm.means_, gmm.covariances_):
        vals, vecs = np.linalg.eigh(c)
        ang = np.degrees(np.arctan2(*vecs[:, 1][::-1]))
        for s in (1, 2):
            ax.add_patch(Ellipse(m, *(2 * s * np.sqrt(vals)), angle=ang,
                                 fill=False, color="crimson", lw=1.2, alpha=.8 / s))
        ax.plot(*m, "x", color="crimson", ms=12, mew=3)
    sz_bot, sz_top = 18, 42  # 대략적인 스트라이크존(인치), 참고용
    ax.add_patch(Rectangle((-8.5, sz_bot), 17, sz_top - sz_bot, fill=False, lw=1.5))
    ax.set_xlim(-30, 30); ax.set_ylim(-5, 65); ax.set_aspect("equal")
    ax.set_xlabel("plate_x (in, 포수 시점)"); ax.set_ylabel("plate_z (in)")
    ax.set_title(f"{pitcher_name} {season} {pitch_type} vs {stand}HB  "
                 f"K={k}, xCTRL={err.mean():.2f}in")
    fig.colorbar(sc, label="투구별 실행 오차 (in)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ---------------------------------------------------------------- CLI
def main(argv=None):
    """노트북에서는 main(["--data", "경로", "--out", "results"]) 처럼 호출."""
    ap = argparse.ArgumentParser(description="KBO xCTRL")
    ap.add_argument("--data", required=True, help="parquet 파일 또는 폴더")
    ap.add_argument("--out", default="results")
    ap.add_argument("--min-pitches", type=int, default=250)
    ap.add_argument("--bootstrap", type=int, default=0, help="반복 횟수 (논문: 100)")
    ap.add_argument("--starters-only", action="store_true")
    ap.add_argument("--pitch-types", nargs="*", help="예: FF SL CU")
    ap.add_argument("--k-method", choices=["cv", "bic", "fixed"], default="bic",
                    help="K 선택 방식 (기본: BIC)")
    ap.add_argument("--k", type=int, default=1, help="--k-method fixed일 때 K")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    df = prepare(load_data(a.data), a.starters_only)
    print(f"투구 {len(df):,}개, 시즌 {sorted(df.season.unique())}")
    summary, errs = run(df, a.min_pitches, a.bootstrap, a.pitch_types, a.k_method, a.k)
    print("선택된 K 분포:", summary["K"].value_counts().sort_index().to_dict())
    summary.to_csv(f"{a.out}/xctrl_by_handedness.csv", index=False, encoding="utf-8-sig")
    season = season_level(summary)
    season.to_csv(f"{a.out}/xctrl_by_season.csv", index=False, encoding="utf-8-sig")
    df.join(errs).dropna(subset=["exec_error_in"]).to_parquet(f"{a.out}/pitch_errors.parquet")

    # 시즌 간 안정성 (논문: 패스트볼 0.65)
    w = season.pivot_table(index=["pitcher", "pitch_type"], columns="season", values="xCTRL")
    seasons = sorted(w.columns)
    for s1, s2 in zip(seasons, seasons[1:]):
        for pt in season.pitch_type.unique():
            sub = w.xs(pt, level="pitch_type")[[s1, s2]].dropna()
            if len(sub) >= 10:
                print(f"  {pt} {s1}->{s2} 상관: {sub.corr().iloc[0, 1]:.2f} (n={len(sub)})")

    # 시즌별 패스트볼 상위 5명 + 1위 투수 그림
    ff = season[season.pitch_type == "FF"]
    for yr, g in ff.groupby("season"):
        print(f"\n[{yr} 포심 xCTRL 상위 5]")
        print(g.head(5)[["pitcher_name", "xCTRL", "n"]].to_string(index=False))
        top = summary[(summary.season == yr) & (summary.pitch_type == "FF") &
                      (summary.pitcher_name == g.iloc[0].pitcher_name)].iloc[0]
        plot_group(df, summary, top.pitcher_name, yr, "FF", top.stand,
                   f"{a.out}/top_FF_{yr}.png")


if __name__ == "__main__":
    main()
