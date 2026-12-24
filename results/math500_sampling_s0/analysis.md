# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **500** (id 0–499)
- Giải mã: sampling T=0.6, top-p=0.95, seed 0. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 36.6 (917) | 49.8 (1202) | 55.0 (1417) | 60.2 (1762) | 62.8 (2043) | 70.4 (2824) | 73.2 (3660) |
| `rpdi_legacy_W16_l1.5` | 37.2 (916) | 51.2 (1219) | 57.0 (1452) | 64.0 (1802) | 68.2 (2074) | 73.2 (2816) | 77.2 (3666) |
| `standard` | 5.6 (1009) | 23.4 (1442) | 37.4 (1789) | 54.8 (2301) | 61.8 (2682) | 72.2 (3723) | 79.4 (4677) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 66.8 | 45.6 | 39.2 | 29.6 | 24.8 | 14.4 | 7.0 |
| `rpdi_legacy_W16_l1.5` | 67.8 | 51.2 | 41.0 | 29.2 | 24.2 | 14.0 | 7.0 |
| `standard` | 93.8 | 75.4 | 59.8 | 41.4 | 33.2 | 19.8 | 7.4 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 99.8 | 99.8 | 99.8 | 99.8 | 99.8 | 99.8 | 99.8 |
| `rpdi_legacy_W16_l1.5` | 98.4 | 98.4 | 98.4 | 98.4 | 98.4 | 98.4 | 98.4 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 500 | 37.2 | 5.6 | +31.6 | [+27.4; +35.8] | [+28.0; +35.2] | 6.29e-44 | 0.91 | – | 2048 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 500 | 57.0 | 37.4 | +19.6 | [+15.2; +24.0] | [+16.0; +23.2] | 1.57e-17 | 0.81 | – | 4096 | Hơn |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 500 | 68.2 | 61.8 | +6.4 | [+2.8; +10.0] | [+3.4; +9.4] | 0.000846 | 0.77 | – | 8192 | Hơn |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 500 | 73.2 | 72.2 | +1.0 | [-2.4; +4.4] | [-2.0; +3.8] | 0.649 | 0.76 | – | 16384 | Không kém hơn quá δ |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 500 | 55.0 | 57.0 | -2.0 | [-5.8; +1.8] | [-5.2; +1.2] | 0.353 | 0.98 | 90% | 4096 | Chưa kết luận |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 500 | 62.8 | 68.2 | -5.4 | [-9.2; -1.6] | [-8.4; -2.2] | 0.00611 | 0.99 | 16% | 8192 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 500 | 70.4 | 73.2 | -2.8 | [-6.6; +1.0] | [-6.0; +0.4] | 0.17 | 1.00 | -180% | 8192 | Chưa kết luận |
| `hardtrunc_N100@16384` | `rpdi_legacy_W16_l1.5@16384` | 500 | 73.2 | 77.2 | -4.0 | [-7.6; -0.6] | [-7.0; -1.0] | 0.0352 | 1.00 | 282% | 16384 | Kém hơn (chưa chứng minh trong δ) |
| `rpdi_legacy_W16_l1.5@2048` | `standard@16384` | 500 | 57.0 | 79.4 | -22.4 | [-26.4; -18.4] | [-25.8; -19.0] | 1.25e-25 | 0.31 | 47% | 4096 | Kém hơn (chưa chứng minh trong δ) |
| `rpdi_legacy_W16_l1.5@4096` | `standard@16384` | 500 | 68.2 | 79.4 | -11.2 | [-14.8; -7.6] | [-14.2; -8.2] | 1.95e-09 | 0.44 | 36% | 8192 | Kém hơn (chưa chứng minh trong δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@16384` | 500 | 73.2 | 79.4 | -6.2 | [-9.6; -2.8] | [-9.0; -3.4] | 0.000539 | 0.60 | 14% | 16384 | Kém hơn (chưa chứng minh trong δ) |
| `rpdi_legacy_W16_l1.5@16384` | `standard@16384` | 500 | 77.2 | 79.4 | -2.2 | [-5.4; +1.0] | [-5.0; +0.4] | 0.222 | 0.78 | – | 16384 | Chưa kết luận |
| `hardtrunc_N100@4096` | `standard@16384` | 500 | 62.8 | 79.4 | -16.6 | [-20.6; -12.8] | [-20.0; -13.4] | 8.56e-16 | 0.44 | 6% | 8192 | Kém hơn (chưa chứng minh trong δ) |
| `standard@8192` | `standard@16384` | 500 | 72.2 | 79.4 | -7.2 | [-9.6; -5.0] | [-9.2; -5.4] | 2.91e-11 | 0.80 | 0% | 8192 | Kém hơn (chưa chứng minh trong δ) |

- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 161 câu; ngược lại: 3 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 120 câu; ngược lại: 22 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 60 câu; ngược lại: 28 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 41 câu; ngược lại: 36 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 42 câu; ngược lại: 52 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 32 câu; ngược lại: 59 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 38 câu; ngược lại: 52 câu.
- `hardtrunc_N100@16384` so với `rpdi_legacy_W16_l1.5@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 31 câu; ngược lại: 51 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 10 câu; ngược lại: 122 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 17 câu; ngược lại: 73 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 23 câu; ngược lại: 54 câu.
- `rpdi_legacy_W16_l1.5@16384` so với `standard@16384`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 28 câu; ngược lại: 39 câu.
- `hardtrunc_N100@4096` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 16 câu; ngược lại: 99 câu.
- `standard@8192` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 0 câu; ngược lại: 36 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

