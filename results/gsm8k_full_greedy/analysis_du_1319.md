# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1319** (id 0–1318)
- Giải mã: greedy. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 52.5 (433) | 73.0 (518) | 77.9 (546) | 78.8 (566) | 79.0 (578) | 79.1 (599) | 78.9 (617) | 79.0 (689) |
| `rpdi_legacy_W16_l1.5` | 56.4 (443) | 74.5 (526) | 79.1 (558) | 80.1 (583) | 80.3 (602) | 80.1 (636) | 80.4 (667) | 80.4 (795) |
| `standard` | 48.0 (454) | 56.1 (579) | 65.4 (668) | 75.4 (774) | 77.8 (842) | 78.4 (958) | 78.9 (1069) | 78.9 (1506) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 50.9 | 18.9 | 6.7 | 2.5 | 2.2 | 1.8 | 1.8 | 1.7 |
| `rpdi_legacy_W16_l1.5` | 50.0 | 19.5 | 7.4 | 4.2 | 3.4 | 3.1 | 3.1 | 3.1 |
| `standard` | 58.8 | 41.3 | 28.4 | 15.2 | 12.2 | 10.8 | 10.7 | 10.7 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 |
| `rpdi_legacy_W16_l1.5` | 59.7 | 60.1 | 60.2 | 60.2 | 60.2 | 60.2 | 60.2 | 60.2 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1319 | 74.5 | 56.1 | +18.4 | [+15.9; +20.9] | [+16.3; +20.5] | 3.43e-44 | 0.91 | – | 1536 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1319 | 79.1 | 65.4 | +13.7 | [+11.5; +16.0] | [+11.9; +15.6] | 1.06e-32 | 0.83 | – | > 8192 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1319 | 80.3 | 77.8 | +2.5 | [+0.8; +4.2] | [+1.1; +3.9] | 0.00498 | 0.71 | – | > 8192 | Hơn |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1319 | 80.4 | 78.9 | +1.4 | [-0.2; +3.1] | [+0.1; +2.9] | 0.11 | 0.62 | – | > 8192 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1319 | 80.4 | 78.9 | +1.4 | [-0.2; +3.1] | [+0.1; +2.9] | 0.11 | 0.53 | – | > 8192 | Tương đương (±δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1319 | 73.0 | 74.5 | -1.5 | [-3.6; +0.5] | [-3.3; +0.2] | 0.192 | 0.98 | 92% | 1536 | Chưa kết luận |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1319 | 77.9 | 79.1 | -1.2 | [-3.2; +0.7] | [-2.9; +0.4] | 0.255 | 0.98 | 91% | 3072 | Tương đương (±δ) |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1319 | 79.0 | 80.3 | -1.3 | [-3.1; +0.5] | [-2.8; +0.2] | 0.199 | 0.96 | 48% | > 8192 | Tương đương (±δ) |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1319 | 78.9 | 80.4 | -1.4 | [-3.3; +0.4] | [-3.0; +0.1] | 0.148 | 0.92 | 0% | 4096 | Tương đương (±δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1319 | 79.0 | 80.4 | -1.4 | [-3.3; +0.5] | [-3.0; +0.2] | 0.173 | 0.87 | 5% | > 8192 | Tương đương (±δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 289 câu; ngược lại: 46 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 217 câu; ngược lại: 36 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 82 câu; ngược lại: 49 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 73 câu; ngược lại: 54 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 73 câu; ngược lại: 54 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 96 câu; ngược lại: 116 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 79 câu; ngược lại: 95 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 69 câu; ngược lại: 86 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 68 câu; ngược lại: 87 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 69 câu; ngược lại: 87 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

