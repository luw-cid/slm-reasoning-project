# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1319** (id 0–1318)
- Giải mã: sampling T=0.6, top-p=0.95, seed 1. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 53.5 (441) | 72.2 (531) | 76.8 (564) | 78.3 (594) | 78.5 (612) | 78.7 (640) | 78.8 (661) | 79.1 (723) |
| `rpdi_legacy_W16_l1.5` | 52.5 (449) | 73.1 (540) | 77.2 (576) | 79.8 (609) | 80.7 (626) | 80.9 (647) | 80.8 (662) | 81.0 (705) |
| `standard` | 42.8 (461) | 55.3 (597) | 62.2 (701) | 74.1 (833) | 77.9 (915) | 80.7 (1017) | 81.4 (1081) | 82.7 (1223) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 55.2 | 20.1 | 8.9 | 4.1 | 3.2 | 2.3 | 1.9 | 1.1 |
| `rpdi_legacy_W16_l1.5` | 53.8 | 20.5 | 10.5 | 4.5 | 3.0 | 1.5 | 1.4 | 0.9 |
| `standard` | 62.8 | 45.6 | 34.8 | 19.4 | 13.2 | 7.7 | 5.5 | 1.9 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 92.9 | 92.9 | 92.9 | 92.9 | 92.9 | 92.9 | 92.9 | 92.9 |
| `rpdi_legacy_W16_l1.5` | 63.0 | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1319 | 73.1 | 55.3 | +17.8 | [+15.4; +20.3] | [+15.8; +19.9] | 1.34e-43 | 0.90 | – | 1536 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1319 | 77.2 | 62.2 | +14.9 | [+12.5; +17.4] | [+12.9; +17.0] | 9.88e-33 | 0.82 | – | 2048 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1319 | 80.7 | 77.9 | +2.8 | [+1.1; +4.5] | [+1.4; +4.2] | 0.00231 | 0.68 | – | 3072 | Hơn |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1319 | 80.8 | 81.4 | -0.6 | [-2.1; +1.0] | [-1.9; +0.7] | 0.501 | 0.61 | – | 4096 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1319 | 81.0 | 82.7 | -1.7 | [-3.2; -0.2] | [-3.0; -0.4] | 0.0371 | 0.58 | – | 4096 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1319 | 72.2 | 73.1 | -0.9 | [-3.3; +1.4] | [-2.8; +1.1] | 0.478 | 0.98 | 95% | 1536 | Tương đương (±δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1319 | 76.8 | 77.2 | -0.4 | [-2.5; +1.7] | [-2.2; +1.4] | 0.779 | 0.98 | 97% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1319 | 78.5 | 80.7 | -2.1 | [-4.0; -0.3] | [-3.7; -0.6] | 0.0325 | 0.98 | 24% | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1319 | 78.8 | 80.8 | -2.0 | [-3.9; -0.2] | [-3.6; -0.5] | 0.0464 | 1.00 | 425% | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1319 | 79.1 | 81.0 | -2.0 | [-3.9; -0.2] | [-3.6; -0.5] | 0.045 | 1.02 | 218% | 3072 | Kém hơn (chưa chứng minh trong δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 277 câu; ngược lại: 42 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 246 câu; ngược lại: 49 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 89 câu; ngược lại: 52 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 50 câu; ngược lại: 58 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 40 câu; ngược lại: 62 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 114 câu; ngược lại: 126 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 99 câu; ngược lại: 104 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 66 câu; ngược lại: 94 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 66 câu; ngược lại: 92 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 65 câu; ngược lại: 91 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

