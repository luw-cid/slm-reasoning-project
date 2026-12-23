# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1219** (id 100–1318)
- Giải mã: sampling T=0.6, top-p=0.95, seed 1. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 53.9 (442) | 72.1 (533) | 76.8 (567) | 78.3 (598) | 78.5 (617) | 78.7 (646) | 78.8 (668) | 79.1 (735) |
| `rpdi_legacy_W16_l1.5` | 52.1 (449) | 72.6 (540) | 76.7 (576) | 79.3 (610) | 80.1 (628) | 80.4 (650) | 80.3 (665) | 80.6 (709) |
| `standard` | 42.6 (460) | 55.0 (597) | 61.8 (702) | 73.9 (834) | 77.4 (918) | 80.6 (1023) | 81.2 (1089) | 82.4 (1233) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 55.7 | 20.3 | 9.0 | 4.3 | 3.4 | 2.4 | 2.1 | 1.2 |
| `rpdi_legacy_W16_l1.5` | 54.0 | 20.7 | 10.6 | 4.7 | 3.1 | 1.6 | 1.4 | 0.9 |
| `standard` | 62.8 | 45.6 | 35.1 | 19.7 | 13.6 | 7.9 | 5.6 | 1.9 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 93.1 | 93.1 | 93.1 | 93.1 | 93.1 | 93.1 | 93.1 | 93.1 |
| `rpdi_legacy_W16_l1.5` | 62.9 | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1219 | 72.6 | 55.0 | +17.6 | [+15.0; +20.2] | [+15.4; +19.8] | 1.44e-39 | 0.90 | – | 1536 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1219 | 76.7 | 61.8 | +14.9 | [+12.5; +17.5] | [+12.9; +17.0] | 1.15e-30 | 0.82 | – | 2048 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1219 | 80.1 | 77.4 | +2.7 | [+0.8; +4.5] | [+1.1; +4.3] | 0.00498 | 0.68 | – | 3072 | Hơn |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1219 | 80.3 | 81.2 | -0.9 | [-2.5; +0.7] | [-2.3; +0.4] | 0.315 | 0.61 | – | 3072 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1219 | 80.6 | 82.4 | -1.9 | [-3.4; -0.3] | [-3.2; -0.6] | 0.022 | 0.57 | – | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1219 | 72.1 | 72.6 | -0.5 | [-3.0; +1.8] | [-2.5; +1.5] | 0.738 | 0.99 | 97% | 1536 | Tương đương (±δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1219 | 76.8 | 76.7 | +0.1 | [-2.1; +2.2] | [-1.8; +1.9] | 1 | 0.98 | 101% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1219 | 78.5 | 80.1 | -1.6 | [-3.7; +0.3] | [-3.4; +0.0] | 0.123 | 0.98 | 39% | 3072 | Chưa kết luận |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1219 | 78.8 | 80.3 | -1.5 | [-3.5; +0.5] | [-3.2; +0.2] | 0.165 | 1.01 | 264% | 3072 | Chưa kết luận |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1219 | 79.1 | 80.6 | -1.5 | [-3.4; +0.4] | [-3.1; +0.2] | 0.162 | 1.04 | 178% | 3072 | Chưa kết luận |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 253 câu; ngược lại: 39 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 226 câu; ngược lại: 44 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 82 câu; ngược lại: 49 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 44 câu; ngược lại: 55 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 35 câu; ngược lại: 58 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 109 câu; ngược lại: 115 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 95 câu; ngược lại: 94 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 66 câu; ngược lại: 86 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 66 câu; ngược lại: 84 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 65 câu; ngược lại: 83 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

