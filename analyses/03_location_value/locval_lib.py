"""위치 가치(투구 위치가 실점 기대값을 얼마나 바꾸나) 계산 함수. ABS 이후(2024~) 데이터용.

1) 기대 득점표 RE288: (아웃, 주자 8가지, 볼, 스트라이크) 상태에서 그 이닝이 끝날 때까지 나는 평균 득점
2) 투구 득점 가치 rv = (이 공 이후 상태의 기대 득점 + 이 공에서 난 득점) - (이 공 이전 상태의 기대 득점)
   음수일수록 투수에게 이득. 이 데이터는 타석 결과·득점·주자가 타석 단위로만 기록돼 있어서,
   득점은 타석의 마지막 공에서 났다고 보고, 타석 중 도루·폭투로 바뀐 주자는 반영하지 못한다.
3) ABS 존: 공 중심 기준 경계 (데이터로 확인)
   좌우 |x| <= 27.2cm (존 폭 47.18cm의 절반 23.59cm + 공 반지름 약 3.7cm)
   위 z <= sz_top + 3.6cm, 아래 z >= sz_bot - 3.0cm (아래는 두 면 판정 때문에 반지름보다 조금 좁다)
"""
import glob
import os
import numpy as np
import pandas as pd

CM_PER_FT = 30.48
X_EDGE_CM, TOP_PAD_CM, BOT_PAD_CM = 27.2, 3.6, 3.0
HALF = ["game_pk", "inning", "inning_topbot"]


DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "v0")


def load(path=DATA, seasons=(2024, 2025, 2026)):
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{path}/*.parquet"))], ignore_index=True)
    df["season"] = pd.to_datetime(df["game_date"]).dt.year
    df = df[df.season.isin(seasons)].sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    df["bases"] = (df.on_1b.notna().astype(int) + 2 * df.on_2b.notna().astype(int) + 4 * df.on_3b.notna().astype(int))
    return df


def run_values(df):
    """RE288을 만들고 공마다 득점 가치(rv)를 붙인다."""
    pa = df.groupby(["game_pk", "at_bat_number"], sort=False).agg(
        inning=("inning", "first"), inning_topbot=("inning_topbot", "first"),
        outs=("outs_when_up", "first"), bases=("bases", "first"),
        runs=("runs_scored", "first"), post_outs=("post_outs", "first")).reset_index()
    pa = pa.sort_values(["game_pk", "at_bat_number"])
    pa["runs"] = pa.runs.fillna(0)
    g = pa.groupby(HALF, sort=False)
    pa["runs_to_end"] = g.runs.transform(lambda s: s[::-1].cumsum()[::-1])
    pa["half_runs"] = g.runs.transform("sum")
    pa["half_complete"] = g.post_outs.transform("last").eq(3) & ~((pa.inning >= 9) & (pa.inning_topbot == "bot"))
    pa["next_outs"] = g.outs.shift(-1); pa["next_bases"] = g.bases.shift(-1)

    d = df.merge(pa[["game_pk", "at_bat_number", "runs_to_end", "half_complete", "next_outs", "next_bases", "runs"]],
                 on=["game_pk", "at_bat_number"], how="left")
    d = d[d.pitch_number > 0].copy()
    key = ["outs_when_up", "bases", "balls", "strikes"]
    est = d[d.half_complete & d.balls.between(0, 3) & d.strikes.between(0, 2)]
    re = est.groupby(key).runs_to_end.mean().rename("re")
    re0 = re.xs((0, 0), level=("balls", "strikes"))   # 타석 시작(0-0) 기대 득점, (아웃, 주자)

    d = d.join(re, on=key)
    last = d.groupby(["game_pk", "at_bat_number"]).pitch_number.transform("max") == d.pitch_number
    nb = d.groupby(["game_pk", "at_bat_number"]).balls.shift(-1)
    ns = d.groupby(["game_pk", "at_bat_number"]).strikes.shift(-1)
    mid = pd.MultiIndex.from_arrays([d.outs_when_up, d.bases, nb, ns])
    re_next_mid = re.reindex(mid).to_numpy()
    nxt = pd.MultiIndex.from_arrays([d.next_outs, d.next_bases])
    re_next_pa = np.where(d.next_outs.isna(), 0.0, re0.reindex(nxt).to_numpy())
    d["rv"] = np.where(last, d.runs + re_next_pa, re_next_mid) - d.re
    d["rv"] = d.rv.where(np.isfinite(d.rv))
    return d, re


def zone_geometry(d):
    """공 중심과 ABS 스트라이크 영역 경계 사이의 거리(cm). 음수 = 영역 안."""
    x = d.plate_x * CM_PER_FT
    z = d.plate_z * CM_PER_FT
    top = d.sz_top * CM_PER_FT + TOP_PAD_CM
    bot = d.sz_bot * CM_PER_FT - BOT_PAD_CM
    dx = np.abs(x) - X_EDGE_CM          # 좌우로 경계 밖이면 양수
    dz = np.maximum(bot - z, z - top)    # 상하로 경계 밖이면 양수
    outside = np.hypot(np.clip(dx, 0, None), np.clip(dz, 0, None))
    inside = np.maximum(dx, dz)          # 영역 안이면 가장 가까운 경계까지의 거리(음수)
    d = d.copy()
    d["edge_dist_cm"] = np.where((dx > 0) | (dz > 0), outside, inside)
    # 타자 기준 좌우: + 바깥쪽, - 몸쪽 (포수 시점 좌표에서 우타자는 -가 몸쪽)
    d["x_out_cm"] = np.where(d.stand == "R", x, -x)
    d["z_frac"] = (z - d.sz_bot * CM_PER_FT) / ((d.sz_top - d.sz_bot) * CM_PER_FT)
    return d


def pitch_class(pt):
    return np.select([pd.Series(pt).isin(["FF", "SI", "FC"]), pd.Series(pt).isin(["SL", "CU", "SV", "ST", "KC"])],
                     ["직구 계열", "브레이킹"], "오프스피드")


FEATURES = ["x_out_cm", "z_frac", "balls", "strikes", "cls_code", "same_hand"]


def add_model_inputs(d):
    rel = d.groupby("pitcher").release_pos_x.median()
    d = d.copy()
    d["rhp"] = d.pitcher.map(rel) < 0                       # 릴리스 위치가 음수면 우투수
    d["same_hand"] = (d.rhp & d.stand.eq("R")) | (~d.rhp & d.stand.eq("L"))
    d["cls"] = pitch_class(d.pitch_type.fillna(""))
    d["cls_code"] = d.cls.map({"직구 계열": 0, "브레이킹": 1, "오프스피드": 2})
    return d.dropna(subset=["plate_x", "plate_z", "sz_top", "sz_bot", "rv"])


def location_value(d, seed=0):
    """시즌을 하나씩 빼고 학습해 그 시즌의 공을 예측(교차 적합). 위치 가치 = 예측 득점 가치 - 같은 카운트·구종 계열·좌우 조합의 평균 예측.
    결과(타구 질, 운)는 빼고 '그 위치에 던진 것'의 평균 가치만 남긴다."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    d = d.copy(); d["xrv"] = np.nan
    for s in sorted(d.season.unique()):
        tr, te = d.season != s, d.season == s
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=200, categorical_features=[4, 5], random_state=seed)
        m.fit(d.loc[tr, FEATURES].astype(float), d.loc[tr, "rv"])
        d.loc[te, "xrv"] = m.predict(d.loc[te, FEATURES].astype(float))
    base = d.groupby(["season", "balls", "strikes", "cls_code", "same_hand"]).xrv.transform("mean")
    d["loc_rv"] = d.xrv - base
    return d
