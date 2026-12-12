"""조건부 목표 + 수축(shrinkage) 실험용 함수.

목표 = 묶음(투수, 시즌, 구종, 타자 좌우) 평균 위치를 출발점으로,
조건 칸(c)마다 평균 위치를 구한 뒤 칸의 표본 수에 따라 묶음 평균 쪽으로 당긴다.
    target(g, c) = (n_gc * mean_gc + lam * mean_g) / (n_gc + lam)
lam = 0 이면 칸 평균 그대로, lam -> 무한대면 묶음 평균(조건 무시)과 같다.
평가는 학습에 쓰지 않은 공(교차검증)에서 목표까지의 평균 거리(인치)로 한다.
"""
import glob
import os
import numpy as np
import pandas as pd

GROUP = ["pitcher", "season", "pitch_type", "stand"]


DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "v0")


def load(path=DATA, min_pitches=250):
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{path}/*.parquet"))], ignore_index=True)
    df["season"] = pd.to_datetime(df["game_date"]).dt.year
    df = df[df.pitch_number > 0].sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)

    # 직전 공 (같은 타석 안에서만). 위치가 없는 공도 순서에는 포함
    same_pa = df.duplicated(["game_pk", "at_bat_number"], keep="first")
    prev_type = df.pitch_type.shift(1).where(same_pa)
    prev_x = df.plate_x.shift(1).where(same_pa)
    prev_z = df.plate_z.shift(1).where(same_pa)
    mid = (df.sz_top + df.sz_bot) / 2
    inside = np.where(df.stand == "R", prev_x < 0, prev_x > 0)   # 포수 시점: 우타자는 -가 몸쪽
    df["prev_pitch"] = np.where(prev_type.isna(), "초구",
                        np.where(prev_type == df.pitch_type, "같은 구종", "다른 구종"))
    df["prev_loc"] = np.where(prev_x.isna() | prev_z.isna(), "없음",
                      np.where(inside, "몸쪽", "바깥쪽") + np.where(prev_z >= mid, "높게", "낮게"))
    df["count3"] = np.select([df.strikes > df.balls, df.balls > df.strikes], ["투수 유리", "타자 유리"], "동등")
    df["count12"] = df.balls.astype(str) + "-" + df.strikes.astype(str)
    df["runners"] = np.where(df[["on_1b", "on_2b", "on_3b"]].notna().any(axis=1), "주자 있음", "주자 없음")
    df["outs"] = df.outs_when_up.astype("Int64").astype(str) + "아웃"

    # 타자 유형: 같은 시즌 출루율(안타+볼넷+사구)/타석의 3분위. 타석 결과는 타석 마지막 공에서만 센다
    last = df.groupby(["game_pk", "at_bat_number"]).pitch_number.transform("max") == df.pitch_number
    pa = df[last & df.events.notna()]
    on = pa.events.isin(["single", "double", "triple", "home_run", "walk", "hit_by_pitch"])
    obp = on.groupby([pa.batter, pa.season]).mean().rename("obp")
    npa = pa.groupby(["batter", "season"]).size().rename("pa")
    b = pd.concat([obp, npa], axis=1).reset_index()
    b = b[b.pa >= 100]
    b["batter_tier"] = b.groupby("season").obp.transform(lambda s: pd.qcut(s, 3, labels=["하위", "중위", "상위"]).astype(str))
    df = df.merge(b[["batter", "season", "batter_tier"]], on=["batter", "season"], how="left")
    df["batter_tier"] = df.batter_tier.fillna("표본 적음")

    df = df.dropna(subset=["plate_x", "plate_z"])
    df["x"], df["z"] = df.plate_x * 12, df.plate_z * 12
    df = df[df.groupby(GROUP).x.transform("size") >= min_pitches].reset_index(drop=True)
    return df


def iqr_keep(d):
    """메인 분석처럼 묶음별 1.5*IQR 밖의 공은 목표를 추정할 때만 뺀다."""
    out = np.ones(len(d), bool)
    for c in ["x", "z"]:
        q1 = d.groupby(GROUP)[c].transform(lambda s: s.quantile(.25))
        q3 = d.groupby(GROUP)[c].transform(lambda s: s.quantile(.75))
        i = q3 - q1
        out &= (d[c] >= q1 - 1.5 * i) & (d[c] <= q3 + 1.5 * i)
    return out


def cv_spread(df, cond, lams=(0, 5, 10, 20, 50, 100, 200, 500), k=5, seed=0):
    """조건 칸 목표의 교차검증 평균 거리. cond: 조건 컬럼 리스트 (빈 리스트 = 묶음 평균)."""
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, k, len(df))
    res = {lam: [] for lam in lams}
    base = []
    keep = iqr_keep(df)
    for f in range(k):
        tr = df[(fold != f) & keep]; te = df[fold == f]
        gm = tr.groupby(GROUP)[["x", "z"]].mean().rename(columns={"x": "gx", "z": "gz"})
        t = te.join(gm, on=GROUP)
        base.append(np.hypot(t.x - t.gx, t.z - t.gz))
        if not cond:
            continue
        cm = tr.groupby(GROUP + cond).agg(cx=("x", "mean"), cz=("z", "mean"), n=("x", "size"))
        t = t.join(cm, on=GROUP + cond)
        t["n"] = t.n.fillna(0); t["cx"] = t.cx.fillna(t.gx); t["cz"] = t.cz.fillna(t.gz)
        for lam in lams:
            w = t.n / (t.n + lam) if lam > 0 else (t.n > 0).astype(float)
            tx = w * t.cx + (1 - w) * t.gx; tz = w * t.cz + (1 - w) * t.gz
            res[lam].append(np.hypot(t.x - tx, t.z - tz))
    b = pd.concat(base).mean()
    if not cond:
        return {"base": b}
    scores = {lam: pd.concat(v).mean() for lam, v in res.items()}
    best = min(scores, key=scores.get)
    return {"base": b, "scores": scores, "best_lam": best, "best": scores[best],
            "reduction_pct": 100 * (b - scores[best]) / b}


def in_sample_spread(df, cond):
    """같은 데이터로 목표를 만들고 평가한 거리 (과적합 비교용, 수축 없음)."""
    m = df.groupby(GROUP + cond)[["x", "z"]].transform("mean")
    return np.hypot(df.x - m.x, df.z - m.z).mean()


def cv_spread_hier(df, levels, lams=(5, 10, 20, 50, 100, 200), k=5, seed=0):
    """계층적 수축: 조건을 하나씩 더할 때마다 바로 위 단계의 목표 쪽으로 당긴다.
    target_0 = 묶음 평균, target_j = (n_j * 칸 평균_j + lam * target_{j-1}) / (n_j + lam)
    levels: 조건 컬럼을 넣는 순서 (예: ["count3", "prev_pitch", ...])."""
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, k, len(df))
    keep = iqr_keep(df)
    out = {lam: [] for lam in lams}; base = []
    for f in range(k):
        tr = df[(fold != f) & keep]; te = df[fold == f].copy()
        gm = tr.groupby(GROUP)[["x", "z"]].mean()
        te = te.join(gm.rename(columns={"x": "gx", "z": "gz"}), on=GROUP)
        base.append(np.hypot(te.x - te.gx, te.z - te.gz))
        for lam in lams:
            tx, tz = te.gx.to_numpy().copy(), te.gz.to_numpy().copy()
            for j in range(1, len(levels) + 1):
                keys = GROUP + levels[:j]
                cm = tr.groupby(keys).agg(cx=("x", "mean"), cz=("z", "mean"), n=("x", "size"))
                t = te[keys].join(cm, on=keys)
                n = t.n.fillna(0).to_numpy(); w = n / (n + lam)
                tx = np.where(n > 0, w * t.cx.fillna(0).to_numpy() + (1 - w) * tx, tx)
                tz = np.where(n > 0, w * t.cz.fillna(0).to_numpy() + (1 - w) * tz, tz)
            out[lam].append(pd.Series(np.hypot(te.x.to_numpy() - tx, te.z.to_numpy() - tz)))
    b = pd.concat(base).mean()
    scores = {lam: pd.concat(v).mean() for lam, v in out.items()}
    best = min(scores, key=scores.get)
    return {"base": b, "best": scores[best], "best_lam": best, "reduction_pct": 100 * (b - scores[best]) / b}
