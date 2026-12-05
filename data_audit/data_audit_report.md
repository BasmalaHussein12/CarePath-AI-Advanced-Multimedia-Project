# Data Audit Report – AI4FoodDB (CarePath-AI)

Author: Member 1 (Roaa)
Status: FINAL – based on `profile_output.txt` and the visit / complete-case check.

## 1. Scope

Datasets used for the first version of the model: DS7 (Physical Activity), DS8 (Sleep Activity), DS9 (Emotional State) and `participant_information.csv`.
Not used: DS1, DS2, DS3, DS4, DS6, DS10. DS5 (Gut Microbiome) is still ongoing and not released.

## 2. Files and sizes

| File | Rows | Columns | Participants | Duplicates |
|---|---|---|---|---|
| participant_information.csv | 100 | 9 | 100 | 0 |
| DS7 `IPAQ.csv` | 195 | 13 | 99 (missing: A4F_51196) | 0 |
| DS8 `OviedoSleepQuestionnaire.csv` | 196 | 27 | 100 | 0 |
| DS9 `DASS-21.csv` | 196 | 27 | 100 | 0 |

`participant_information.csv` contains an `age` column that is not listed in the AI4FoodDB README.

## 3. Visits and participant linkage

Join key: `id` (`A4F_XXXXX`), present in every table.

Rows per `visit` (identical pattern in the three questionnaires):

| Visit | IPAQ | OSQ | DASS-21 | Participants present in all three |
|---|---|---|---|---|
| 1 | 50 | 50 | 50 | 50 |
| 2 | 98 | 98 | 98 | **98** |
| 3 | 47 | 47 | 47 | 47 |
| empty | 0 | 1 | 1 | – |

Visit by intervention group (IPAQ):

| Group | Visit 1 | Visit 2 | Visit 3 |
|---|---|---|---|
| 1 | 50 | 49 | 0 |
| 2 | 0 | 49 | 47 |

- Each participant has two questionnaire rows: Group 1 at visits 1 and 2, Group 2 at visits 2 and 3.
- **Visit 2 is the only visit shared by both groups** (98 of 100 participants). It is also the same study visit number for everyone.
- Interpretation (inference, not stated in the README): the visit numbers follow the study timeline (V1 start, V2 middle, V3 end, as in DS4 and DS6), and the questionnaires were filled during each group's manual-collection phase. Because of that, visit 2 is the end of the manual phase for Group 1 and the start of it for Group 2.
- OSQ and DASS-21 each contain one completely empty row with no visit value.

## 4. Missing values and data quality

- Missing markers used in the files: `NA`, empty string, and **`\N`** (not documented in the README). `\N` makes pandas read some numeric columns as text.
- Affected columns found so far: `6a_hours_sleep`, `6b_hours_bed`, `1_wind_down`. The other text-typed columns (OSQ items 2_1, 2_2, 2_4, 2_5, 6c, 10a–10e) probably have the same cause and must be cleaned the same way.
- Real missing rate after treating `\N` as missing: `6a_hours_sleep` ≈ 2.0%, `6b_hours_bed` ≈ 2.6%, `1_wind_down` ≈ 1.0%.
- `6b_hours_bed`: min 1.0 looks suspicious (not used in v1).
- IPAQ `categorical_score`: low 26, moderate 66, high 103 (the README calls the classes Inactive / Minimally Active / Active).
- IPAQ MET values verified on sample rows: vigorous 8 MET, moderate 4 MET, walking 3.3 MET × min/day × days/week.
- No duplicate rows in any main file.

## 5. Selected features and final training sample

| Feature | File | Column | Unit | Notes |
|---|---|---|---|---|
| Physical Activity | IPAQ.csv | `total_met` | MET-min/week | No missing values. |
| Sleep Hours | OviedoSleepQuestionnaire.csv | `6a_hours_sleep` | hours | Convert `\N` to missing first. |
| Stress Score | DASS-21.csv | `stress_score` | sum of 7 items (0–21) | Raw sum of items 1, 6, 8, 11, 12, 14, 18; **not** multiplied by 2. |

Sample at visit 2: 98 participants in all three files, **95 with no missing value** in the three columns (3 dropped because of missing values).

| Column | Mean | Std | Min | 25% | 50% | 75% | Max |
|---|---|---|---|---|---|---|---|
| total_met | 1921.9 | 1294.1 | 0 | 832 | 1589 | 2811 | 5609 |
| 6a_hours_sleep | 6.4 | 1.0 | 2.5 | 6.0 | 6.5 | 7.0 | 8.5 |
| stress_score | 4.2 | 4.0 | 0 | 1 | 3 | 6 | 19 |

- All values are within logical ranges (stress_score max 19 ≤ 21).
- `stress_score` is right-skewed (median 3, max 19): keep the high values (valid DASS-21 scores) and rely on scaling.
- 95 rows is a small sample for clustering: keep K small (2–4, as planned) and interpret Silhouette scores carefully.

Note for Member 4: to compute the same Stress Score for a new user, the 7 DASS-21 stress items must be collected; a single word such as "Often" is not enough.

## 6. Digital (smartwatch) data coverage

| Folder | Participants | Typical length |
|---|---|---|
| DS7 active_minutes / additional_physical_activity_data | 95 / 95 | ~14–15 daily records |
| DS7 estimated_VO2 / physical_activity_reports | 94 / 95 | ~16 / ~12 records |
| DS8 additional_sleep_data / sleep_quality | 95 / 94 | ~17 / ~14 nights |
| DS9 eda_sessions | 93 | ~14 records |
| DS9 stress_score (Fitbit, 1–100) | 39 | ~13 days |

Digital files are per participant, time-stamped, about 14 days long, with no `visit` column. The Fitbit stress score covers only 39 participants and has the opposite direction of DASS-21 (higher = better stress management), so it is not used.

## 7. Decisions

1. **Time point (v1): visit 2** of IPAQ, OSQ and DASS-21 → one row per participant, same visit for both groups.
2. **Sleep Hours**: OSQ `6a_hours_sleep` (same time point as the other two questionnaires). Smartwatch `minutes_asleep` can be used later for validation.
3. **Stress**: DASS-21 `stress_score`, not the Fitbit score.
4. **Possible later check**: the first questionnaire per participant (visit 1 for Group 1, visit 2 for Group 2) is an alternative definition of baseline, but it mixes two study visits.

## 8. Recommendation to Member 2

1. Read the three files with `na_values=["NA", "", "\\N"]`.
2. Filter `visit == 2` and merge on `id`.
3. Keep `total_met`, `6a_hours_sleep` and `stress_score`; drop rows with a missing value in these columns (expected final N = 95).
4. Save the result as `lifestyle_features.csv` and document the scaling (StandardScaler) and the column order used.
