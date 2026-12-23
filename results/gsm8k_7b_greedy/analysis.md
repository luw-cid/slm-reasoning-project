# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1219** (id 100–1318)
- Giải mã: greedy, DeepSeek-R1-Distill-Qwen-7B. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 86.4 (362) | 88.9 (373) | 89.6 (376) | 89.8 (378) | 89.8 (379) | 89.8 (380) | 89.8 (382) | 89.8 (389) |
| `rpdi_legacy_W16_l1.5` | 76.4 (409) | 89.3 (434) | 90.4 (440) | 90.6 (441) | 90.6 (442) | 90.6 (443) | 90.6 (444) | 90.6 (447) |
| `standard` | 68.3 (426) | 83.3 (471) | 85.9 (491) | 88.8 (514) | 89.9 (524) | 90.2 (536) | 90.3 (545) | 90.4 (571) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 9.0 | 2.5 | 0.5 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| `rpdi_legacy_W16_l1.5` | 24.5 | 3.9 | 1.2 | 0.2 | 0.1 | 0.1 | 0.1 | 0.1 |
| `standard` | 34.5 | 10.2 | 6.7 | 2.7 | 1.6 | 1.0 | 0.7 | 0.6 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 90.8 | 90.8 | 90.8 | 90.8 | 90.8 | 90.8 | 90.8 | 90.8 |
| `rpdi_legacy_W16_l1.5` | 29.1 | 29.1 | 29.1 | 29.1 | 29.1 | 29.1 | 29.1 | 29.1 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1219 | 89.3 | 83.3 | +5.9 | [+4.4; +7.5] | [+4.7; +7.2] | 3.3e-15 | 0.92 | – | 2048 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1219 | 90.4 | 85.9 | +4.5 | [+3.1; +6.0] | [+3.4; +5.7] | 3.81e-10 | 0.89 | – | 8192 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1219 | 90.6 | 89.9 | +0.7 | [-0.3; +1.6] | [-0.2; +1.5] | 0.256 | 0.84 | – | > 8192 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1219 | 90.6 | 90.3 | +0.2 | [-0.7; +1.1] | [-0.5; +1.1] | 0.728 | 0.81 | – | > 8192 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1219 | 90.6 | 90.4 | +0.2 | [-0.7; +1.1] | [-0.6; +0.9] | 0.86 | 0.78 | – | > 8192 | Tương đương (±δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1219 | 88.9 | 89.3 | -0.3 | [-1.8; +1.1] | [-1.6; +0.9] | 0.747 | 0.86 | 94% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1219 | 89.6 | 90.4 | -0.8 | [-2.1; +0.5] | [-1.9; +0.2] | 0.282 | 0.86 | 82% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1219 | 89.8 | 90.6 | -0.7 | [-2.1; +0.6] | [-1.8; +0.3] | 0.328 | 0.86 | -12% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1219 | 89.8 | 90.6 | -0.7 | [-2.1; +0.6] | [-1.8; +0.3] | 0.328 | 0.86 | -200% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1219 | 89.8 | 90.6 | -0.7 | [-2.1; +0.6] | [-1.8; +0.3] | 0.328 | 0.87 | -350% | 2048 | Tương đương (±δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 82 câu; ngược lại: 10 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 68 câu; ngược lại: 13 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 23 câu; ngược lại: 15 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 18 câu; ngược lại: 15 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 17 câu; ngược lại: 15 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 41 câu; ngược lại: 45 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 30 câu; ngược lại: 40 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 29 câu; ngược lại: 38 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 29 câu; ngược lại: 38 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 29 câu; ngược lại: 38 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

