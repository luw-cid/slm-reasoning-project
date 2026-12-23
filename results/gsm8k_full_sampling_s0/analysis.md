# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1219** (id 100–1318)
- Giải mã: sampling T=0.6, top-p=0.95, seed 0. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 49.5 (441) | 70.7 (533) | 75.1 (566) | 76.5 (595) | 77.2 (613) | 77.4 (639) | 77.7 (656) | 77.9 (701) |
| `rpdi_legacy_W16_l1.5` | 52.7 (448) | 71.0 (537) | 76.5 (573) | 78.0 (602) | 78.7 (620) | 78.3 (647) | 78.9 (669) | 79.1 (713) |
| `standard` | 43.3 (461) | 53.7 (595) | 61.5 (697) | 73.3 (829) | 77.8 (908) | 80.6 (1008) | 81.6 (1072) | 82.0 (1212) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 55.7 | 18.9 | 8.7 | 4.3 | 3.0 | 2.1 | 1.3 | 1.0 |
| `rpdi_legacy_W16_l1.5` | 51.8 | 20.5 | 8.6 | 3.9 | 2.9 | 2.3 | 1.7 | 0.7 |
| `standard` | 62.3 | 45.2 | 34.4 | 19.1 | 13.0 | 7.5 | 5.3 | 2.3 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 93.0 | 93.0 | 93.0 | 93.0 | 93.0 | 93.0 | 93.0 | 93.0 |
| `rpdi_legacy_W16_l1.5` | 62.3 | 62.9 | 62.9 | 62.9 | 62.9 | 62.9 | 62.9 | 62.9 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1219 | 71.0 | 53.7 | +17.3 | [+14.6; +20.0] | [+15.0; +19.6] | 6.09e-33 | 0.90 | – | 1536 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1219 | 76.5 | 61.5 | +15.0 | [+12.5; +17.6] | [+12.9; +17.1] | 3.97e-30 | 0.82 | – | 2048 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1219 | 78.7 | 77.8 | +0.9 | [-0.9; +2.8] | [-0.7; +2.5] | 0.386 | 0.68 | – | 3072 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1219 | 78.9 | 81.6 | -2.7 | [-4.3; -1.1] | [-4.1; -1.3] | 0.00203 | 0.62 | – | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1219 | 79.1 | 82.0 | -3.0 | [-4.5; -1.4] | [-4.3; -1.6] | 0.000469 | 0.59 | – | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1219 | 70.7 | 71.0 | -0.3 | [-2.7; +2.1] | [-2.4; +1.7] | 0.845 | 0.99 | 98% | 1536 | Tương đương (±δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1219 | 75.1 | 76.5 | -1.4 | [-3.5; +0.7] | [-3.2; +0.4] | 0.237 | 0.99 | 91% | 2048 | Chưa kết luận |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1219 | 77.2 | 78.7 | -1.5 | [-3.5; +0.6] | [-3.2; +0.3] | 0.195 | 0.99 | -64% | 2048 | Chưa kết luận |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1219 | 77.7 | 78.9 | -1.2 | [-3.3; +0.8] | [-3.0; +0.5] | 0.281 | 0.98 | 145% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1219 | 77.9 | 79.1 | -1.2 | [-3.3; +0.8] | [-3.0; +0.5] | 0.279 | 0.98 | 142% | 3072 | Tương đương (±δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 272 câu; ngược lại: 61 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 230 câu; ngược lại: 47 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 72 câu; ngược lại: 61 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 38 câu; ngược lại: 71 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 33 câu; ngược lại: 69 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 116 câu; ngược lại: 120 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 83 câu; ngược lại: 100 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 77 câu; ngược lại: 95 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 77 câu; ngược lại: 92 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 76 câu; ngược lại: 91 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

