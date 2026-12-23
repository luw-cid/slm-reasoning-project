# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1319** (id 0–1318)
- Giải mã: greedy, DeepSeek-R1-Distill-Qwen-7B. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 86.2 (361) | 88.8 (372) | 89.4 (375) | 89.6 (376) | 89.6 (377) | 89.6 (379) | 89.6 (380) | 89.6 (387) |
| `rpdi_legacy_W16_l1.5` | 76.6 (408) | 89.3 (432) | 90.4 (438) | 90.6 (439) | 90.6 (440) | 90.6 (441) | 90.6 (441) | 90.6 (444) |
| `standard` | 68.5 (425) | 83.5 (469) | 85.7 (489) | 88.6 (512) | 89.7 (522) | 90.1 (535) | 90.1 (545) | 90.2 (571) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 8.7 | 2.4 | 0.5 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| `rpdi_legacy_W16_l1.5` | 24.0 | 3.6 | 1.1 | 0.2 | 0.1 | 0.1 | 0.1 | 0.1 |
| `standard` | 33.9 | 9.9 | 6.7 | 2.8 | 1.7 | 1.1 | 0.8 | 0.6 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 90.7 | 90.7 | 90.7 | 90.7 | 90.7 | 90.7 | 90.7 | 90.7 |
| `rpdi_legacy_W16_l1.5` | 28.5 | 28.5 | 28.5 | 28.5 | 28.5 | 28.5 | 28.5 | 28.5 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1319 | 89.3 | 83.5 | +5.8 | [+4.4; +7.3] | [+4.5; +7.0] | 8.07e-16 | 0.92 | – | 2048 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1319 | 90.4 | 85.7 | +4.8 | [+3.4; +6.1] | [+3.6; +5.9] | 5.45e-12 | 0.89 | – | > 8192 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1319 | 90.6 | 89.7 | +0.9 | [-0.1; +1.9] | [+0.1; +1.7] | 0.0884 | 0.84 | – | > 8192 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1319 | 90.6 | 90.1 | +0.5 | [-0.5; +1.4] | [-0.3; +1.2] | 0.405 | 0.81 | – | > 8192 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1319 | 90.6 | 90.2 | +0.4 | [-0.5; +1.3] | [-0.4; +1.1] | 0.5 | 0.78 | – | > 8192 | Tương đương (±δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1319 | 88.8 | 89.3 | -0.5 | [-2.0; +0.9] | [-1.7; +0.7] | 0.534 | 0.86 | 91% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1319 | 89.4 | 90.4 | -1.1 | [-2.4; +0.2] | [-2.1; +0.0] | 0.135 | 0.86 | 78% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1319 | 89.6 | 90.6 | -1.0 | [-2.3; +0.2] | [-2.0; +0.1] | 0.16 | 0.86 | -8% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1319 | 89.6 | 90.6 | -1.0 | [-2.3; +0.2] | [-2.0; +0.1] | 0.16 | 0.86 | -117% | 2048 | Tương đương (±δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1319 | 89.6 | 90.6 | -1.0 | [-2.3; +0.2] | [-2.0; +0.1] | 0.16 | 0.87 | -160% | 2048 | Tương đương (±δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 87 câu; ngược lại: 11 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 76 câu; ngược lại: 13 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 27 câu; ngược lại: 15 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 21 câu; ngược lại: 15 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 20 câu; ngược lại: 15 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 43 câu; ngược lại: 50 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 31 câu; ngược lại: 45 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 30 câu; ngược lại: 43 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 30 câu; ngược lại: 43 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 30 câu; ngược lại: 43 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

