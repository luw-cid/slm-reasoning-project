# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1319** (id 0–1318)
- Giải mã: sampling T=0.6, top-p=0.95, seed 0, DeepSeek-R1-Distill-Qwen-7B. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 83.1 (366) | 87.4 (383) | 88.1 (387) | 88.6 (390) | 88.6 (390) | 88.6 (391) | 88.6 (392) | 88.6 (395) |
| `rpdi_legacy_W16_l1.5` | 73.4 (408) | 86.6 (433) | 87.8 (438) | 87.9 (440) | 87.9 (442) | 88.0 (442) | 88.0 (443) | 88.0 (443) |
| `standard` | 66.5 (428) | 81.0 (477) | 83.0 (502) | 86.3 (532) | 87.7 (549) | 89.1 (566) | 89.2 (571) | 89.3 (578) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 12.7 | 3.2 | 1.0 | 0.2 | 0.1 | 0.1 | 0.1 | 0.1 |
| `rpdi_legacy_W16_l1.5` | 24.3 | 3.8 | 0.7 | 0.3 | 0.2 | 0.1 | 0.0 | 0.0 |
| `standard` | 34.3 | 12.0 | 8.3 | 4.2 | 2.9 | 0.7 | 0.5 | 0.0 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 87.4 | 87.4 | 87.4 | 87.4 | 87.4 | 87.4 | 87.4 | 87.4 |
| `rpdi_legacy_W16_l1.5` | 31.4 | 31.4 | 31.4 | 31.4 | 31.4 | 31.4 | 31.4 | 31.4 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1319 | 86.6 | 81.0 | +5.6 | [+4.0; +7.2] | [+4.3; +7.0] | 3.26e-12 | 0.91 | – | 2048 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1319 | 87.8 | 83.0 | +4.8 | [+3.3; +6.3] | [+3.5; +6.1] | 4.16e-10 | 0.87 | – | 3072 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1319 | 87.9 | 87.7 | +0.2 | [-0.8; +1.3] | [-0.7; +1.1] | 0.784 | 0.80 | – | 3072 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1319 | 88.0 | 89.2 | -1.1 | [-2.1; -0.2] | [-1.9; -0.3] | 0.0275 | 0.77 | – | 3072 | Kém hơn một chút (trong δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1319 | 88.0 | 89.3 | -1.3 | [-2.3; -0.3] | [-2.1; -0.5] | 0.0115 | 0.77 | – | 3072 | Kém hơn một chút (trong δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1319 | 87.4 | 86.6 | +0.8 | [-0.7; +2.4] | [-0.5; +2.1] | 0.334 | 0.88 | 115% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1319 | 88.1 | 87.8 | +0.3 | [-1.1; +1.7] | [-0.9; +1.5] | 0.76 | 0.88 | 106% | 3072 | Tương đương (±δ) |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1319 | 88.6 | 87.9 | +0.6 | [-0.8; +2.0] | [-0.6; +1.8] | 0.461 | 0.88 | 367% | 3072 | Tương đương (±δ) |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1319 | 88.6 | 88.0 | +0.5 | [-0.9; +2.0] | [-0.7; +1.7] | 0.525 | 0.89 | 53% | 3072 | Tương đương (±δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1319 | 88.6 | 88.0 | +0.5 | [-0.9; +2.0] | [-0.7; +1.7] | 0.525 | 0.89 | 59% | 3072 | Tương đương (±δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 96 câu; ngược lại: 22 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 84 câu; ngược lại: 21 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 28 câu; ngược lại: 25 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Kém hơn một chút, nằm trong biên δ (KTC 95% nằm trong (−δ, 0))**. Target đúng mà reference sai: 13 câu; ngược lại: 28 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Kém hơn một chút, nằm trong biên δ (KTC 95% nằm trong (−δ, 0))**. Target đúng mà reference sai: 12 câu; ngược lại: 29 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 59 câu; ngược lại: 48 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 50 câu; ngược lại: 46 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 49 câu; ngược lại: 41 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 48 câu; ngược lại: 41 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 48 câu; ngược lại: 41 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

