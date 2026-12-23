# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1219** (id 100–1318)
- Giải mã: sampling T=0.6, top-p=0.95, seed 0, DeepSeek-R1-Distill-Qwen-7B. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 83.2 (366) | 87.5 (383) | 88.2 (388) | 88.7 (391) | 88.7 (391) | 88.7 (392) | 88.7 (393) | 88.7 (396) |
| `rpdi_legacy_W16_l1.5` | 73.5 (409) | 86.7 (434) | 87.9 (438) | 87.9 (441) | 88.0 (442) | 88.1 (443) | 88.1 (443) | 88.1 (443) |
| `standard` | 66.4 (429) | 81.1 (478) | 83.3 (503) | 86.6 (531) | 88.2 (546) | 89.3 (561) | 89.5 (565) | 89.5 (568) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 12.8 | 3.2 | 1.1 | 0.2 | 0.1 | 0.1 | 0.1 | 0.1 |
| `rpdi_legacy_W16_l1.5` | 24.4 | 3.7 | 0.6 | 0.3 | 0.2 | 0.1 | 0.0 | 0.0 |
| `standard` | 34.6 | 11.9 | 8.0 | 3.9 | 2.5 | 0.6 | 0.3 | 0.0 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 88.1 | 88.1 | 88.1 | 88.1 | 88.1 | 88.1 | 88.1 | 88.1 |
| `rpdi_legacy_W16_l1.5` | 31.7 | 31.7 | 31.7 | 31.7 | 31.7 | 31.7 | 31.7 | 31.7 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1219 | 86.7 | 81.1 | +5.6 | [+3.9; +7.2] | [+4.2; +7.0] | 3.77e-11 | 0.91 | – | 2048 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1219 | 87.9 | 83.3 | +4.6 | [+3.0; +6.2] | [+3.3; +5.9] | 7.32e-09 | 0.87 | – | 2048 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1219 | 88.0 | 88.2 | -0.2 | [-1.2; +0.9] | [-1.1; +0.7] | 0.883 | 0.81 | – | 2048 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1219 | 88.1 | 89.5 | -1.4 | [-2.4; -0.4] | [-2.2; -0.6] | 0.00763 | 0.78 | – | 2048 | Kém hơn một chút (trong δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1219 | 88.1 | 89.5 | -1.4 | [-2.4; -0.4] | [-2.2; -0.6] | 0.00763 | 0.78 | – | 2048 | Kém hơn một chút (trong δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1219 | 87.5 | 86.7 | +0.8 | [-0.8; +2.5] | [-0.6; +2.2] | 0.373 | 0.88 | 115% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1219 | 88.2 | 87.9 | +0.2 | [-1.3; +1.8] | [-1.1; +1.6] | 0.836 | 0.89 | 105% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1219 | 88.7 | 88.0 | +0.7 | [-0.8; +2.2] | [-0.6; +2.0] | 0.456 | 0.89 | -300% | 3072 | Tương đương (±δ) |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1219 | 88.7 | 88.1 | +0.6 | [-0.9; +2.1] | [-0.7; +1.9] | 0.52 | 0.89 | 59% | 3072 | Tương đương (±δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1219 | 88.7 | 88.1 | +0.6 | [-0.9; +2.1] | [-0.7; +1.9] | 0.52 | 0.89 | 59% | 3072 | Tương đương (±δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 89 câu; ngược lại: 21 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 76 câu; ngược lại: 20 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 22 câu; ngược lại: 24 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Kém hơn một chút, nằm trong biên δ (KTC 95% nằm trong (−δ, 0))**. Target đúng mà reference sai: 10 câu; ngược lại: 27 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Kém hơn một chút, nằm trong biên δ (KTC 95% nằm trong (−δ, 0))**. Target đúng mà reference sai: 10 câu; ngược lại: 27 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 56 câu; ngược lại: 46 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 48 câu; ngược lại: 45 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 48 câu; ngược lại: 40 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 47 câu; ngược lại: 40 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 47 câu; ngược lại: 40 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

