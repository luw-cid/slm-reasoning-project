# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1219** (id 100–1318)
- Giải mã: sampling T=0.6, top-p=0.95, seed 0, RLVR checkpoint-400 và mô hình gốc. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 49.5 (441) | 70.7 (533) | 75.1 (566) | 76.5 (595) | 77.2 (613) | 77.4 (639) | 77.7 (656) | 77.9 (701) |
| `rlvr_hardtrunc_N100` | 59.7 (408) | 74.1 (464) | 75.9 (475) | 76.3 (479) | 76.3 (480) | 76.3 (481) | 76.3 (482) | 76.4 (483) |
| `rlvr_rpdi_legacy_W16_l1.5` | 62.3 (416) | 75.1 (455) | 76.8 (463) | 76.9 (467) | 77.1 (470) | 77.1 (472) | 77.1 (475) | 77.1 (479) |
| `rlvr_standard` | 61.5 (423) | 75.6 (457) | 76.6 (466) | 77.4 (475) | 77.6 (481) | 77.7 (491) | 77.8 (499) | 77.9 (509) |
| `rpdi_legacy_W16_l1.5` | 52.7 (448) | 71.0 (537) | 76.5 (573) | 78.0 (602) | 78.7 (620) | 78.3 (647) | 78.9 (669) | 79.1 (713) |
| `standard` | 43.3 (461) | 53.7 (595) | 61.5 (697) | 73.3 (829) | 77.8 (908) | 80.6 (1008) | 81.6 (1072) | 82.0 (1212) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 55.7 | 18.9 | 8.7 | 4.3 | 3.0 | 2.1 | 1.3 | 1.0 |
| `rlvr_hardtrunc_N100` | 40.7 | 8.2 | 1.9 | 0.4 | 0.2 | 0.1 | 0.1 | 0.0 |
| `rlvr_rpdi_legacy_W16_l1.5` | 30.3 | 5.9 | 1.5 | 0.7 | 0.2 | 0.2 | 0.2 | 0.1 |
| `rlvr_standard` | 30.4 | 5.2 | 2.5 | 1.4 | 1.1 | 0.8 | 0.5 | 0.2 |
| `rpdi_legacy_W16_l1.5` | 51.8 | 20.5 | 8.6 | 3.9 | 2.9 | 2.3 | 1.7 | 0.7 |
| `standard` | 62.3 | 45.2 | 34.4 | 19.1 | 13.0 | 7.5 | 5.3 | 2.3 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 93.0 | 93.0 | 93.0 | 93.0 | 93.0 | 93.0 | 93.0 | 93.0 |
| `rlvr_hardtrunc_N100` | 88.6 | 88.6 | 88.6 | 88.6 | 88.6 | 88.6 | 88.6 | 88.6 |
| `rlvr_rpdi_legacy_W16_l1.5` | 26.0 | 26.1 | 26.1 | 26.1 | 26.1 | 26.1 | 26.1 | 26.1 |
| `rlvr_standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `rpdi_legacy_W16_l1.5` | 62.3 | 62.9 | 62.9 | 62.9 | 62.9 | 62.9 | 62.9 | 62.9 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rlvr_standard@768` | `standard@768` | 1219 | 75.6 | 53.7 | +21.9 | [+19.1; +24.8] | [+19.5; +24.3] | 3.71e-46 | 0.77 | – | 2048 | Hơn |
| `rlvr_standard@768` | `rpdi_legacy_W16_l1.5@768` | 1219 | 75.6 | 71.0 | +4.6 | [+2.1; +7.1] | [+2.5; +6.6] | 0.000364 | 0.85 | 127% | 2048 | Hơn |
| `rlvr_rpdi_legacy_W16_l1.5@768` | `rlvr_standard@768` | 1219 | 75.1 | 75.6 | -0.5 | [-1.9; +0.9] | [-1.7; +0.7] | 0.576 | 1.00 | 98% | 2048 | Tương đương (±δ) |
| `rlvr_hardtrunc_N100@768` | `rlvr_standard@768` | 1219 | 74.1 | 75.6 | -1.6 | [-3.5; +0.5] | [-3.3; +0.2] | 0.153 | 1.01 | 93% | 2048 | Chưa kết luận |
| `rlvr_rpdi_legacy_W16_l1.5@768` | `rlvr_hardtrunc_N100@768` | 1219 | 75.1 | 74.1 | +1.1 | [-0.8; +3.0] | [-0.6; +2.6] | 0.319 | 0.98 | 105% | 2048 | Tương đương (±δ) |
| `rlvr_standard@1024` | `standard@1024` | 1219 | 76.6 | 61.5 | +15.1 | [+12.4; +17.9] | [+12.8; +17.4] | 1.17e-25 | 0.67 | – | 2048 | Hơn |
| `rlvr_standard@1024` | `rpdi_legacy_W16_l1.5@1024` | 1219 | 76.6 | 76.5 | +0.1 | [-2.2; +2.4] | [-1.8; +2.0] | 1 | 0.81 | 101% | 2048 | Tương đương (±δ) |
| `rlvr_rpdi_legacy_W16_l1.5@1024` | `rlvr_standard@1024` | 1219 | 76.8 | 76.6 | +0.2 | [-1.2; +1.5] | [-1.0; +1.3] | 0.905 | 0.99 | 101% | 2048 | Tương đương (±δ) |
| `rlvr_hardtrunc_N100@1024` | `rlvr_standard@1024` | 1219 | 75.9 | 76.6 | -0.7 | [-2.6; +1.1] | [-2.3; +0.9] | 0.504 | 1.02 | 95% | 2048 | Tương đương (±δ) |
| `rlvr_rpdi_legacy_W16_l1.5@1024` | `rlvr_hardtrunc_N100@1024` | 1219 | 76.8 | 75.9 | +0.9 | [-0.9; +2.7] | [-0.6; +2.5] | 0.379 | 0.98 | 106% | 2048 | Tương đương (±δ) |
| `rlvr_standard@2048` | `standard@2048` | 1219 | 77.6 | 77.8 | -0.2 | [-2.4; +2.1] | [-2.1; +1.7] | 0.943 | 0.53 | – | 2048 | Tương đương (±δ) |
| `rlvr_standard@2048` | `rpdi_legacy_W16_l1.5@2048` | 1219 | 77.6 | 78.7 | -1.1 | [-3.2; +1.1] | [-2.9; +0.7] | 0.375 | 0.78 | -18% | 2048 | Tương đương (±δ) |
| `rlvr_rpdi_legacy_W16_l1.5@2048` | `rlvr_standard@2048` | 1219 | 77.1 | 77.6 | -0.5 | [-1.8; +0.8] | [-1.6; +0.6] | 0.532 | 0.98 | 400% | 2048 | Tương đương (±δ) |
| `rlvr_hardtrunc_N100@2048` | `rlvr_standard@2048` | 1219 | 76.3 | 77.6 | -1.3 | [-3.2; +0.6] | [-2.9; +0.2] | 0.198 | 1.00 | 900% | 2048 | Tương đương (±δ) |
| `rlvr_rpdi_legacy_W16_l1.5@2048` | `rlvr_hardtrunc_N100@2048` | 1219 | 77.1 | 76.3 | +0.8 | [-1.0; +2.6] | [-0.7; +2.4] | 0.426 | 0.98 | 44% | 2048 | Tương đương (±δ) |
| `rlvr_standard@4096` | `standard@4096` | 1219 | 77.8 | 81.6 | -3.9 | [-5.9; -1.8] | [-5.6; -2.1] | 0.000372 | 0.47 | – | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `rlvr_standard@4096` | `rpdi_legacy_W16_l1.5@4096` | 1219 | 77.8 | 78.9 | -1.1 | [-3.3; +1.1] | [-3.0; +0.7] | 0.341 | 0.75 | 142% | 2048 | Tương đương (±δ) |
| `rlvr_rpdi_legacy_W16_l1.5@4096` | `rlvr_standard@4096` | 1219 | 77.1 | 77.8 | -0.7 | [-1.9; +0.6] | [-1.7; +0.4] | 0.374 | 0.95 | 117% | 2048 | Tương đương (±δ) |
| `rlvr_hardtrunc_N100@4096` | `rlvr_standard@4096` | 1219 | 76.3 | 77.8 | -1.5 | [-3.3; +0.4] | [-3.0; +0.1] | 0.145 | 0.97 | 138% | 2048 | Chưa kết luận |
| `rlvr_rpdi_legacy_W16_l1.5@4096` | `rlvr_hardtrunc_N100@4096` | 1219 | 77.1 | 76.3 | +0.8 | [-1.0; +2.6] | [-0.7; +2.4] | 0.426 | 0.99 | 85% | 2048 | Tương đương (±δ) |
| `rlvr_standard@8192` | `standard@8192` | 1219 | 77.9 | 82.0 | -4.2 | [-6.2; -2.1] | [-5.9; -2.5] | 8.81e-05 | 0.42 | – | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `rlvr_standard@8192` | `rpdi_legacy_W16_l1.5@8192` | 1219 | 77.9 | 79.1 | -1.2 | [-3.4; +1.0] | [-3.0; +0.7] | 0.306 | 0.71 | 142% | 3072 | Chưa kết luận |
| `rlvr_rpdi_legacy_W16_l1.5@8192` | `rlvr_standard@8192` | 1219 | 77.1 | 77.9 | -0.7 | [-2.1; +0.6] | [-1.8; +0.3] | 0.314 | 0.94 | 118% | 2048 | Tương đương (±δ) |
| `rlvr_hardtrunc_N100@8192` | `rlvr_standard@8192` | 1219 | 76.4 | 77.9 | -1.5 | [-3.3; +0.4] | [-3.0; +0.1] | 0.145 | 0.95 | 135% | 2048 | Chưa kết luận |
| `rlvr_rpdi_legacy_W16_l1.5@8192` | `rlvr_hardtrunc_N100@8192` | 1219 | 77.1 | 76.4 | +0.7 | [-1.1; +2.5] | [-0.7; +2.3] | 0.478 | 0.99 | 87% | 2048 | Tương đương (±δ) |

- `rlvr_standard@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 325 câu; ngược lại: 58 câu.
- `rlvr_standard@768` so với `rpdi_legacy_W16_l1.5@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 148 câu; ngược lại: 92 câu.
- `rlvr_rpdi_legacy_W16_l1.5@768` so với `rlvr_standard@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 37 câu; ngược lại: 43 câu.
- `rlvr_hardtrunc_N100@768` so với `rlvr_standard@768`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 70 câu; ngược lại: 89 câu.
- `rlvr_rpdi_legacy_W16_l1.5@768` so với `rlvr_hardtrunc_N100@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 79 câu; ngược lại: 66 câu.
- `rlvr_standard@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 254 câu; ngược lại: 70 câu.
- `rlvr_standard@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 102 câu; ngược lại: 101 câu.
- `rlvr_rpdi_legacy_W16_l1.5@1024` so với `rlvr_standard@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 36 câu; ngược lại: 34 câu.
- `rlvr_hardtrunc_N100@1024` so với `rlvr_standard@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 67 câu; ngược lại: 76 câu.
- `rlvr_rpdi_legacy_W16_l1.5@1024` so với `rlvr_hardtrunc_N100@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 70 câu; ngược lại: 59 câu.
- `rlvr_standard@2048` so với `standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 96 câu; ngược lại: 98 câu.
- `rlvr_standard@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 85 câu; ngược lại: 98 câu.
- `rlvr_rpdi_legacy_W16_l1.5@2048` so với `rlvr_standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 29 câu; ngược lại: 35 câu.
- `rlvr_hardtrunc_N100@2048` so với `rlvr_standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 60 câu; ngược lại: 76 câu.
- `rlvr_rpdi_legacy_W16_l1.5@2048` so với `rlvr_hardtrunc_N100@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 69 câu; ngược lại: 59 câu.
- `rlvr_standard@4096` so với `standard@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 61 câu; ngược lại: 108 câu.
- `rlvr_standard@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 86 câu; ngược lại: 100 câu.
- `rlvr_rpdi_legacy_W16_l1.5@4096` so với `rlvr_standard@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 27 câu; ngược lại: 35 câu.
- `rlvr_hardtrunc_N100@4096` so với `rlvr_standard@4096`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 59 câu; ngược lại: 77 câu.
- `rlvr_rpdi_legacy_W16_l1.5@4096` so với `rlvr_hardtrunc_N100@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 69 câu; ngược lại: 59 câu.
- `rlvr_standard@8192` so với `standard@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 57 câu; ngược lại: 108 câu.
- `rlvr_standard@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 86 câu; ngược lại: 101 câu.
- `rlvr_rpdi_legacy_W16_l1.5@8192` so với `rlvr_standard@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 27 câu; ngược lại: 36 câu.
- `rlvr_hardtrunc_N100@8192` so với `rlvr_standard@8192`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 59 câu; ngược lại: 77 câu.
- `rlvr_rpdi_legacy_W16_l1.5@8192` so với `rlvr_hardtrunc_N100@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 68 câu; ngược lại: 59 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

