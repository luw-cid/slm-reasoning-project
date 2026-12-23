# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1319** (id 0–1318)
- Giải mã: sampling T=0.6, top-p=0.95, seed 2. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 50.0 (442) | 70.3 (533) | 76.0 (567) | 77.3 (595) | 77.8 (613) | 78.0 (639) | 78.2 (660) | 78.3 (715) |
| `rpdi_legacy_W16_l1.5` | 53.7 (449) | 73.2 (537) | 78.5 (572) | 80.4 (603) | 80.5 (622) | 81.0 (649) | 81.0 (668) | 81.3 (707) |
| `standard` | 44.8 (460) | 54.5 (596) | 61.9 (702) | 73.4 (839) | 76.5 (922) | 79.9 (1032) | 80.9 (1107) | 82.3 (1277) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 55.0 | 20.6 | 8.5 | 4.2 | 3.1 | 2.1 | 1.7 | 1.0 |
| `rpdi_legacy_W16_l1.5` | 52.2 | 20.4 | 9.3 | 4.3 | 3.3 | 2.2 | 1.6 | 0.6 |
| `standard` | 62.4 | 46.1 | 36.1 | 19.4 | 13.6 | 8.8 | 6.4 | 2.8 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 93.3 | 93.3 | 93.3 | 93.3 | 93.3 | 93.3 | 93.3 | 93.3 |
| `rpdi_legacy_W16_l1.5` | 61.8 | 62.4 | 62.4 | 62.4 | 62.4 | 62.4 | 62.4 | 62.4 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1319 | 73.2 | 54.5 | +18.7 | [+16.1; +21.2] | [+16.5; +20.8] | 6.62e-46 | 0.90 | – | 1536 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1319 | 78.5 | 61.9 | +16.6 | [+14.2; +19.0] | [+14.6; +18.6] | 1.97e-40 | 0.82 | – | 3072 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1319 | 80.5 | 76.5 | +4.0 | [+2.2; +5.9] | [+2.5; +5.5] | 2.49e-05 | 0.67 | – | 4096 | Hơn |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1319 | 81.0 | 80.9 | +0.2 | [-1.4; +1.7] | [-1.1; +1.5] | 0.925 | 0.60 | – | 8192 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1319 | 81.3 | 82.3 | -1.1 | [-2.6; +0.5] | [-2.4; +0.2] | 0.202 | 0.55 | – | 8192 | Tương đương (±δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1319 | 70.3 | 73.2 | -2.9 | [-5.2; -0.5] | [-4.9; -0.8] | 0.0206 | 0.99 | 85% | 1536 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1319 | 76.0 | 78.5 | -2.5 | [-4.5; -0.5] | [-4.2; -0.8] | 0.019 | 0.99 | 85% | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1319 | 77.8 | 80.5 | -2.7 | [-4.8; -0.7] | [-4.5; -1.0] | 0.0109 | 0.99 | 32% | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1319 | 78.2 | 81.0 | -2.9 | [-4.9; -0.9] | [-4.6; -1.2] | 0.00567 | 0.99 | -1800% | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1319 | 78.3 | 81.3 | -3.0 | [-5.0; -1.0] | [-4.6; -1.3] | 0.00438 | 1.01 | 379% | 3072 | Kém hơn (chưa chứng minh trong δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 289 câu; ngược lại: 43 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 259 câu; ngược lại: 40 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 104 câu; ngược lại: 51 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 58 câu; ngược lại: 56 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 45 câu; ngược lại: 59 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 109 câu; ngược lại: 147 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 77 câu; ngược lại: 110 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 77 câu; ngược lại: 113 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 71 câu; ngược lại: 109 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 70 câu; ngược lại: 109 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

