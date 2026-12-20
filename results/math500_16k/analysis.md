# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **500** (id 0–499)
- Giải mã greedy. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 41.8 (900) | 52.8 (1167) | 56.6 (1372) | 60.8 (1695) | 62.6 (1973) | 65.4 (2911) | 65.8 (4635) |
| `rpdi_legacy_W16_l1.5` | 41.8 (910) | 53.8 (1191) | 59.2 (1413) | 64.6 (1757) | 67.0 (2038) | 69.4 (2963) | 69.6 (4669) |
| `standard` | 10.2 (1004) | 29.2 (1412) | 41.4 (1730) | 56.0 (2211) | 60.4 (2599) | 64.4 (3921) | 65.2 (6315) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 62.8 | 44.6 | 36.8 | 28.8 | 25.6 | 21.2 | 20.8 |
| `rpdi_legacy_W16_l1.5` | 65.0 | 48.2 | 38.2 | 30.2 | 26.0 | 21.6 | 20.6 |
| `standard` | 89.2 | 69.6 | 56.2 | 40.6 | 35.4 | 30.2 | 29.0 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 99.6 | 99.6 | 99.6 | 99.6 | 99.6 | 99.6 | 99.6 |
| `rpdi_legacy_W16_l1.5` | 98.8 | 98.8 | 98.8 | 98.8 | 98.8 | 98.8 | 98.8 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 500 | 41.8 | 10.2 | +31.6 | [+27.4; +35.8] | [+28.2; +35.0] | 6.69e-43 | 0.91 | – | 3072 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 500 | 59.2 | 41.4 | +17.8 | [+14.0; +21.6] | [+14.6; +21.0] | 1.08e-18 | 0.82 | – | 4096 | Hơn |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 500 | 67.0 | 60.4 | +6.6 | [+2.8; +10.6] | [+3.2; +10.0] | 0.00133 | 0.78 | – | > 16384 | Hơn |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 500 | 69.4 | 64.4 | +5.0 | [+1.2; +8.6] | [+2.0; +8.2] | 0.0105 | 0.76 | – | > 16384 | Hơn |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 500 | 56.6 | 59.2 | -2.6 | [-6.4; +1.2] | [-5.8; +0.6] | 0.213 | 0.97 | 85% | 4096 | Chưa kết luận |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 500 | 62.6 | 67.0 | -4.4 | [-8.2; -0.6] | [-7.6; -1.2] | 0.0298 | 0.97 | 33% | 8192 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 500 | 65.4 | 69.4 | -4.0 | [-7.8; -0.2] | [-7.2; -0.8] | 0.0544 | 0.98 | 20% | > 16384 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@16384` | `rpdi_legacy_W16_l1.5@16384` | 500 | 65.8 | 69.6 | -3.8 | [-7.8; +0.0] | [-7.0; -0.6] | 0.0699 | 0.99 | 14% | > 16384 | Chưa kết luận |
| `rpdi_legacy_W16_l1.5@2048` | `standard@16384` | 500 | 59.2 | 65.2 | -6.0 | [-10.0; -2.0] | [-9.2; -2.8] | 0.00387 | 0.22 | 75% | 4096 | Kém hơn (chưa chứng minh trong δ) |
| `rpdi_legacy_W16_l1.5@4096` | `standard@16384` | 500 | 67.0 | 65.2 | +1.8 | [-2.0; +5.6] | [-1.4; +5.0] | 0.412 | 0.32 | 137% | > 16384 | Không kém hơn quá δ |
| `rpdi_legacy_W16_l1.5@8192` | `standard@16384` | 500 | 69.4 | 65.2 | +4.2 | [+0.4; +8.0] | [+1.0; +7.4] | 0.0354 | 0.47 | 625% | > 16384 | Hơn |
| `rpdi_legacy_W16_l1.5@16384` | `standard@16384` | 500 | 69.6 | 65.2 | +4.4 | [+0.6; +8.2] | [+1.4; +7.6] | 0.0263 | 0.74 | – | > 16384 | Hơn |
| `hardtrunc_N100@4096` | `standard@16384` | 500 | 62.6 | 65.2 | -2.6 | [-6.6; +1.4] | [-6.0; +0.8] | 0.237 | 0.31 | 46% | 8192 | Chưa kết luận |
| `standard@8192` | `standard@16384` | 500 | 64.4 | 65.2 | -0.8 | [-1.6; -0.2] | [-1.6; -0.2] | 0.125 | 0.62 | 0% | 8192 | Kém hơn một chút (trong δ) |

- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 162 câu; ngược lại: 4 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 101 câu; ngược lại: 12 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 67 câu; ngược lại: 34 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 57 câu; ngược lại: 32 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 40 câu; ngược lại: 53 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 36 câu; ngược lại: 58 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 39 câu; ngược lại: 59 câu.
- `hardtrunc_N100@16384` so với `rpdi_legacy_W16_l1.5@16384`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 40 câu; ngược lại: 59 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 36 câu; ngược lại: 66 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@16384`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 52 câu; ngược lại: 43 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@16384`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 56 câu; ngược lại: 35 câu.
- `rpdi_legacy_W16_l1.5@16384` so với `standard@16384`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 56 câu; ngược lại: 34 câu.
- `hardtrunc_N100@4096` so với `standard@16384`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 45 câu; ngược lại: 58 câu.
- `standard@8192` so với `standard@16384`: **Kém hơn một chút, nằm trong biên δ (KTC 95% nằm trong (−δ, 0))**. Target đúng mà reference sai: 0 câu; ngược lại: 4 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

