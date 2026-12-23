# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1319** (id 0–1318)
- Giải mã: sampling T=0.6, top-p=0.95, seed 0. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 50.0 (441) | 71.4 (531) | 75.7 (565) | 77.0 (593) | 77.6 (611) | 77.7 (636) | 78.0 (652) | 78.2 (695) |
| `rpdi_legacy_W16_l1.5` | 52.8 (447) | 71.3 (537) | 76.9 (573) | 78.2 (601) | 78.9 (619) | 78.6 (646) | 79.2 (668) | 79.3 (713) |
| `standard` | 43.3 (461) | 54.0 (595) | 61.6 (696) | 73.8 (827) | 78.3 (904) | 81.0 (1002) | 82.1 (1064) | 82.5 (1199) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 55.6 | 18.7 | 8.7 | 4.2 | 2.9 | 2.0 | 1.3 | 0.9 |
| `rpdi_legacy_W16_l1.5` | 51.6 | 20.6 | 8.4 | 3.9 | 3.0 | 2.4 | 1.7 | 0.7 |
| `standard` | 62.2 | 45.3 | 34.2 | 18.7 | 12.7 | 7.2 | 5.2 | 2.2 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 92.7 | 92.7 | 92.7 | 92.7 | 92.7 | 92.7 | 92.7 | 92.7 |
| `rpdi_legacy_W16_l1.5` | 62.5 | 63.0 | 63.0 | 63.0 | 63.0 | 63.0 | 63.0 | 63.0 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1319 | 71.3 | 54.0 | +17.3 | [+14.6; +19.9] | [+15.1; +19.5] | 4.96e-35 | 0.90 | – | 1536 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1319 | 76.9 | 61.6 | +15.2 | [+12.8; +17.7] | [+13.2; +17.4] | 4.08e-33 | 0.82 | – | 2048 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1319 | 78.9 | 78.3 | +0.6 | [-1.1; +2.4] | [-0.8; +2.0] | 0.554 | 0.68 | – | 3072 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1319 | 79.2 | 82.1 | -3.0 | [-4.5; -1.4] | [-4.2; -1.6] | 0.000396 | 0.63 | – | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1319 | 79.3 | 82.5 | -3.2 | [-4.8; -1.7] | [-4.5; -1.9] | 7.69e-05 | 0.59 | – | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1319 | 71.4 | 71.3 | +0.2 | [-2.2; +2.6] | [-1.8; +2.2] | 0.95 | 0.99 | 101% | 1536 | Tương đương (±δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1319 | 75.7 | 76.9 | -1.2 | [-3.3; +0.8] | [-3.0; +0.5] | 0.289 | 0.99 | 92% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1319 | 77.6 | 78.9 | -1.4 | [-3.4; +0.7] | [-3.0; +0.4] | 0.215 | 0.99 | -125% | 2048 | Chưa kết luận |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1319 | 78.0 | 79.2 | -1.1 | [-3.1; +0.9] | [-2.8; +0.5] | 0.303 | 0.98 | 138% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1319 | 78.2 | 79.3 | -1.1 | [-3.1; +0.8] | [-2.8; +0.5] | 0.301 | 0.97 | 136% | 2048 | Tương đương (±δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 296 câu; ngược lại: 68 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 252 câu; ngược lại: 51 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 74 câu; ngược lại: 66 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 39 câu; ngược lại: 78 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 34 câu; ngược lại: 76 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 130 câu; ngược lại: 128 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 92 câu; ngược lại: 108 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 85 câu; ngược lại: 103 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 85 câu; ngược lại: 100 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 84 câu; ngược lại: 99 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

