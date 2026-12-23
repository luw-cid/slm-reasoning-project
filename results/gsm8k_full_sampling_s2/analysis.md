# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1219** (id 100–1318)
- Giải mã: sampling T=0.6, top-p=0.95, seed 2. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 49.8 (442) | 70.3 (534) | 76.0 (568) | 77.3 (597) | 77.8 (617) | 78.0 (644) | 78.1 (666) | 78.3 (725) |
| `rpdi_legacy_W16_l1.5` | 53.5 (449) | 72.8 (538) | 78.3 (573) | 80.1 (605) | 80.2 (623) | 80.7 (652) | 80.8 (670) | 81.1 (706) |
| `standard` | 44.8 (460) | 54.1 (596) | 61.9 (702) | 73.1 (840) | 76.3 (923) | 79.8 (1035) | 80.6 (1112) | 82.1 (1288) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 55.3 | 21.0 | 8.6 | 4.5 | 3.3 | 2.2 | 1.8 | 1.1 |
| `rpdi_legacy_W16_l1.5` | 52.3 | 20.4 | 9.5 | 4.3 | 3.4 | 2.2 | 1.6 | 0.6 |
| `standard` | 62.3 | 46.3 | 36.3 | 19.4 | 13.7 | 8.9 | 6.6 | 2.9 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 93.3 | 93.3 | 93.3 | 93.3 | 93.3 | 93.3 | 93.3 | 93.3 |
| `rpdi_legacy_W16_l1.5` | 61.8 | 62.3 | 62.3 | 62.3 | 62.3 | 62.3 | 62.3 | 62.3 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1219 | 72.8 | 54.1 | +18.7 | [+16.2; +21.2] | [+16.6; +20.8] | 6.15e-43 | 0.90 | – | 1536 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1219 | 78.3 | 61.9 | +16.3 | [+13.9; +18.9] | [+14.2; +18.5] | 5.25e-36 | 0.82 | – | 3072 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1219 | 80.2 | 76.3 | +3.9 | [+2.1; +5.9] | [+2.4; +5.6] | 7.8e-05 | 0.68 | – | 4096 | Hơn |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1219 | 80.8 | 80.6 | +0.2 | [-1.5; +1.8] | [-1.2; +1.6] | 0.923 | 0.60 | – | 8192 | Tương đương (±δ) |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1219 | 81.1 | 82.1 | -1.1 | [-2.6; +0.6] | [-2.4; +0.2] | 0.218 | 0.55 | – | 8192 | Tương đương (±δ) |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1219 | 70.3 | 72.8 | -2.5 | [-4.9; -0.1] | [-4.5; -0.4] | 0.0578 | 0.99 | 87% | 1536 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1219 | 76.0 | 78.3 | -2.2 | [-4.3; -0.2] | [-4.0; -0.5] | 0.0465 | 0.99 | 86% | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1219 | 77.8 | 80.2 | -2.5 | [-4.6; -0.3] | [-4.3; -0.7] | 0.0276 | 0.99 | 38% | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1219 | 78.1 | 80.8 | -2.7 | [-4.8; -0.7] | [-4.4; -1.0] | 0.0125 | 0.99 | -1550% | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1219 | 78.3 | 81.1 | -2.8 | [-4.8; -0.7] | [-4.5; -1.1] | 0.00976 | 1.03 | 362% | 3072 | Kém hơn (chưa chứng minh trong δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 267 câu; ngược lại: 39 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 238 câu; ngược lại: 39 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 96 câu; ngược lại: 48 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 54 câu; ngược lại: 52 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 41 câu; ngược lại: 54 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 102 câu; ngược lại: 132 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 72 câu; ngược lại: 99 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 72 câu; ngược lại: 102 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 66 câu; ngược lại: 99 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 65 câu; ngược lại: 99 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

