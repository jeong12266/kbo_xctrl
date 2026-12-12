---
license: cc-by-4.0
language:
- en
- ko
pretty_name: KBO Play-by-Play (v0)
task_categories: [tabular-regression]
tags: [baseball, kbo, sports, play-by-play, statcast]
configs:
  - config_name: default
    data_files:
      - split: train
        path: "v0/kbo_pbp_*.parquet"
---

> **안내**: 이 파일은 원본 데이터셋 [slothman3878/kbo_playbyplay](https://huggingface.co/datasets/slothman3878/kbo_playbyplay)의 설명(데이터셋 카드)을 그대로 가져온 것입니다. 작성자는 원본 데이터셋 제작자이며, 라이선스는 CC BY 4.0입니다. 이 저장소의 분석 코드와 결과는 원본 데이터를 가공한 것입니다.


# KBO Play-by-Play, 2023-2026 (v0)

One row per pitch, 882,837 rows over 2,880 regular-season games, derived from NAVER Sports 문자중계 (a handful of games repaired from Daum Sports). A Statcast/Retrosheet-style representation of KBO games: pitches, plate-appearance outcomes, base-out state and the transitions between them. Column names follow MLB Statcast wherever the meaning matches, so the same analysis code runs on both.

Built with [**kbo_pbp**](https://github.com/slothman3878/kbo_pbp_naver_sports) — the extraction code, the column schema and the validation harness that produced the accuracy figures below. Use it to rebuild this dataset, extend it to other seasons, or check the parsing yourself. [**demo.ipynb**](https://github.com/slothman3878/kbo_pbp_naver_sports/blob/main/demo.ipynb) works through loading this file, aggregating batting lines, plotting the strike zone, and building a 24-state run-expectancy table.

| season | games | pitches | plate appearances | batters |
|---|---|---|---|---|
| 2023 | 720 | 219,934 | 56,401 | 293 |
| 2024 | 720 | 223,326 | 57,409 | 298 |
| 2025 | 720 | 217,971 | 56,140 | 299 |
| 2026 | 720 | 221,606 | 56,869 | 291 |

## Columns

`v0/schema.yaml` is the authority: all 48 columns, with types, nullability and units. Four things to know before doing arithmetic:

- **Units are mixed.** Speed is km/h; the pitch-tracking block (locations, velocities, accelerations) is in feet, inherited from PITCHf/x.
- **`plate_z` is derived**, not supplied — solved from the trajectory. NAVER's `crossPlateY` is the reference plane the crossing is measured at, not the pitch's height, and it is not the same every season: 2023 measures at the front edge of the plate, 2024 onward at its middle. Each season is solved at its own plane.
- **Outcomes are coded**, into a closed set of 15 values: `single`, `strikeout`, `sac_fly`, `fielders_choice` and so on.
- **Pitch types are localised.** `pitch_type` and `pitch_name` are Statcast's codes and English names (`FF` / `4-Seam Fastball`); the Korean label they were mapped from is kept in `_naver_pitch_name`. Beyond that and player names, no Korean text is included — see the usage notice below.

## Accuracy

Every batter's season line was aggregated from these rows and diffed against the official season stats. At-bats, hits, doubles, triples, home runs, walks, hit-by-pitch and strikeouts match **exactly for every batter in every season**, 2023-2026.

Getting there took a few source-side repairs, all documented in the code:

- **Dropped and replayed events.** NAVER's feed occasionally loses events (three games) or re-sends chunks of a game out of order (three 2024 games). Those games are repaired from Daum Sports' copy of the same KBO feed. NAVER's game state and pitch tracking are kept wherever the two agree, so a few dozen recovered pitches carry count, speed and pitch type but no trajectory.
- **Scorer's changes.** Five plays were re-scored by the official scorer after the fact (four errors changed to hits, one double to a triple). The feed keeps the original call; the dataset follows the official ruling, confirmed against each game's box score.
- **Incomplete official lines.** One traded player's 2025 official line covers only half his season; his line here was checked game by game against box scores instead.

Pitch tracking carries its own noise, which is **not** corrected here. Vertical acceleration `az` is occasionally reported as positive, meaning the ball accelerated upward, which does not happen; these readings cluster by park and by time of season. One park ran ~90 such pitches per 10,000 from March to May 2026 and none afterwards. Rates are highest early in every season and settle by midsummer. Since the check only catches physically impossible values, subtler errors from the same source are certainly present — treat early-season tracking with caution.

## Caveats

- Regular season only. Preseason, the All-Star game and the postseason are excluded, matching the official totals this was validated against.
- Seasons are rebuilt when the source or the parser improves. Pin a specific revision if you need a stable cut.
- 2022 and earlier carry no pitch tracking at all.
- Baserunners resolve through the batting order, so they are only meaningful at plate-appearance boundaries.
- Sacrifices are the official scorer's judgement, taken from the source's wording — they are not derivable from the game state.
- There is no human-readable play description in v0. A generated English one, composed from the structured fields rather than copied from the source, is planned.

# Source

The dataset was generated from publicly available KBO play-by-play information provided through NAVER Sports 문자중계, with a handful of games repaired from Daum Sports' 문자중계, using [kbo_pbp](https://github.com/slothman3878/kbo_pbp_naver_sports). Unofficial, and not affiliated with or endorsed by the KBO, NAVER or Kakao.

# Data Usage Notice

This dataset does not contain the original NAVER Sports or Daum Sports commentary text. Only structured baseball event records derived from the source information are included.

The original source material may be subject to separate terms and rights. Users are responsible for complying with applicable terms of service and regulations when using this dataset.

# License

This dataset is released under the Creative Commons Attribution 4.0 International (CC BY 4.0) License.
