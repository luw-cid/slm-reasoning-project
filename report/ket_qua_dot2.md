# Thí nghiệm bổ sung (cập nhật 24/12/2026): đủ GSM8K, MATH500, mô hình 1,5B và 7B

Bản này thay bản 20/12. Khác biệt: GSM8K chạy đủ bộ kiểm tra thay cho 500 câu; thêm mô hình 7B; so sánh ở **cùng một ngân sách** và chỉ tới 8.192 token, theo góp ý của thầy (mô hình nhỏ thì không kết luận ở 16.384 token). Số liệu 500 câu và 16.384 token vẫn còn trong `results/` và trong lịch sử git của file này.

## 1. Thiết lập

- **Mô hình:** DeepSeek-R1-Distill-Qwen-1.5B (fp16) và DeepSeek-R1-Distill-Qwen-7B (bf16), vLLM 0.6.3.
- **Ba phương pháp:** Standard (nghĩ tự do); RPDI-EE16 (`rpdi_legacy`, W = 16, λ = 1,5); cắt cứng (dừng nghĩ ở token 100).
- **Tham số giữ nguyên.** W và λ chọn trên 100 câu đầu GSM8K với bản 1,5B, không chỉnh lại cho MATH500 hay 7B.
- **Dữ liệu:** GSM8K 1.219 câu (1.319 câu trừ 100 câu đã dùng chọn tham số); MATH500 đủ 500 câu.
- **Giải mã:** greedy, và sampling T = 0,6, top-p = 0,95. Sampling có 3 seed ở GSM8K 1,5B, các trường hợp còn lại 1 seed.
- **Ngân sách:** mỗi (câu, phương pháp) sinh một lần, các ngân sách nhỏ suy ra bằng cách cắt ngắn. Vì vậy các cột trong một hàng không độc lập với nhau.
- **Thống kê:** KTC 95% bootstrap theo câu; kiểm định McNemar (1 seed) hoặc hoán vị dấu theo câu (3 seed). Biên δ = 3 điểm, chốt trước.

## 2. Accuracy % (số token trung bình)

### GSM8K, 1,5B, greedy
| | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|
| Standard | 65,0 (670) | 77,7 (844) | 78,8 (1.069) | 78,7 (1.502) |
| Cắt cứng N = 100 | 77,5 (547) | 78,5 (579) | 78,4 (619) | 78,5 (693) |
| RPDI-EE16 | 79,1 (558) | 80,3 (604) | 80,4 (673) | 80,4 (808) |
| Token RPDI so với Standard | −17% | −28% | −37% | −46% |

### GSM8K, 1,5B, sampling, trung bình 3 seed
| | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|
| Standard | 61,7 (700) | 77,2 (917) | 81,2 (1.091) | 82,2 (1.245) |
| Cắt cứng N = 100 | 76,0 (567) | 77,8 (616) | 78,2 (664) | 78,4 (721) |
| RPDI-EE16 | 77,2 (574) | 79,7 (624) | 80,0 (668) | 80,2 (709) |
| Token RPDI so với Standard | −18% | −32% | −39% | −43% |

### GSM8K, 7B, greedy
| | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|
| Standard | 85,9 (491) | 89,9 (524) | 90,3 (545) | 90,4 (571) |
| Cắt cứng N = 100 | 89,6 (376) | 89,8 (379) | 89,8 (382) | 89,8 (389) |
| RPDI-EE16 | 90,4 (440) | 90,6 (442) | 90,6 (444) | 90,6 (447) |
| Token RPDI so với Standard | −11% | −16% | −19% | −22% |

### GSM8K, 7B, sampling, seed 0
| | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|
| Standard | 83,3 (503) | 88,2 (546) | 89,5 (565) | 89,5 (568) |
| Cắt cứng N = 100 | 88,2 (388) | 88,7 (391) | 88,7 (393) | 88,7 (396) |
| RPDI-EE16 | 87,9 (438) | 88,0 (442) | 88,1 (443) | 88,1 (443) |
| Token RPDI so với Standard | −13% | −19% | −22% | −22% |

### MATH500, 1,5B, greedy
| | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|
| Standard | 10,2 (1.004) | 41,4 (1.730) | 60,4 (2.599) | 64,4 (3.921) |
| Cắt cứng N = 100 | 41,8 (900) | 56,6 (1.372) | 62,6 (1.973) | 65,4 (2.911) |
| RPDI-EE16 | 41,8 (910) | 59,2 (1.413) | 67,0 (2.038) | 69,4 (2.963) |
| Token RPDI so với Standard | −9% | −18% | −22% | −24% |

### MATH500, 1,5B, sampling, seed 0
| | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|
| Standard | 5,6 (1.009) | 37,4 (1.789) | 61,8 (2.682) | 72,2 (3.723) |
| Cắt cứng N = 100 | 36,6 (917) | 55,0 (1.417) | 62,8 (2.043) | 70,4 (2.824) |
| RPDI-EE16 | 37,2 (916) | 57,0 (1.452) | 68,2 (2.074) | 73,2 (2.816) |
| Token RPDI so với Standard | −9% | −19% | −23% | −24% |

### MATH500, 7B, greedy
| | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|
| Standard | 11,8 (976) | 44,8 (1.694) | 71,2 (2.429) | 82,0 (3.117) |
| Cắt cứng N = 100 | 57,6 (762) | 71,0 (1.111) | 78,6 (1.495) | 83,0 (1.897) |
| RPDI-EE16 | 54,8 (806) | 69,2 (1.154) | 75,8 (1.521) | 79,0 (1.939) |
| Token RPDI so với Standard | −17% | −32% | −37% | −38% |

### MATH500, 7B, sampling, seed 0
| | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|
| Standard | 9,0 (975) | 41,2 (1.735) | 72,2 (2.485) | 85,8 (3.123) |
| Cắt cứng N = 100 | 52,4 (758) | 69,0 (1.113) | 76,8 (1.481) | 81,6 (1.866) |
| RPDI-EE16 | 51,4 (809) | 68,4 (1.175) | 77,0 (1.572) | 81,2 (1.983) |
| Token RPDI so với Standard | −17% | −32% | −37% | −37% |

## 3. RPDI-EE16 trừ Standard, cùng ngân sách (điểm, KTC 95%)

In đậm: KTC không chứa 0.

| | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|
| GSM8K 1,5B greedy | **+14,1 [+11,7; +16,5]** | **+2,6 [+0,8; +4,3]** | +1,6 [−0,2; +3,3] | +1,7 [0,0; +3,5] |
| GSM8K 1,5B sampling, 3 seed | **+15,4 [+13,8; +17,1]** | **+2,5 [+1,4; +3,7]** | **−1,1 [−2,2; −0,1]** | **−2,0 [−2,9; −1,0]** |
| GSM8K 7B greedy | **+4,5 [+3,1; +6,0]** | +0,7 [−0,3; +1,6] | +0,2 [−0,7; +1,1] | +0,2 [−0,7; +1,1] |
| GSM8K 7B sampling, seed 0 | **+4,6 [+3,0; +6,2]** | −0,2 [−1,2; +0,9] | **−1,4 [−2,4; −0,4]** | **−1,4 [−2,4; −0,4]** |
| MATH500 1,5B greedy | **+31,6 [+27,4; +35,8]** | **+17,8 [+14,0; +21,6]** | **+6,6 [+2,8; +10,6]** | **+5,0 [+1,2; +8,6]** |
| MATH500 1,5B sampling, seed 0 | **+31,6 [+27,4; +35,8]** | **+19,6 [+15,2; +24,0]** | **+6,4 [+2,8; +10,0]** | +1,0 [−2,4; +4,4] |
| MATH500 7B greedy | **+43,0 [+38,6; +47,6]** | **+24,4 [+20,2; +28,6]** | **+4,6 [+1,2; +8,0]** | −3,0 [−6,2; +0,2] |
| MATH500 7B sampling, seed 0 | **+42,4 [+38,0; +46,8]** | **+27,2 [+22,8; +31,6]** | **+4,8 [+1,4; +8,2]** | **−4,6 [−7,6; −1,6]** |

- **1.024 token:** RPDI-EE16 hơn ở cả 8 trường hợp, từ +4,5 đến +43,0 điểm.
- **4.096 token:** trên MATH500 vẫn hơn 4,6–6,6 điểm; trên GSM8K không còn lợi thế rõ, với sampling thấp hơn 1,1–1,4 điểm.
- **8.192 token, sampling:** RPDI-EE16 thấp hơn Standard ở 3 trong 4 trường hợp, nặng nhất là 7B trên MATH500 (−4,6 điểm, p = 0,003). Đổi lại nó dùng ít hơn 22–43% số token.

## 4. RPDI-EE16 trừ cắt cứng, cùng ngân sách (điểm, KTC 95%)

In đậm: KTC không chứa 0.

| | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|
| GSM8K 1,5B greedy | +1,6 [−0,5; +3,6] | +1,8 [−0,1; +3,7] | **+2,0 [+0,1; +3,9]** | +1,9 [0,0; +3,8] |
| GSM8K 1,5B sampling, 3 seed | +1,2 [−0,1; +2,4] | **+1,9 [+0,7; +3,1]** | **+1,8 [+0,6; +3,0]** | **+1,8 [+0,7; +3,0]** |
| GSM8K 7B greedy | +0,8 [−0,5; +2,1] | +0,7 [−0,6; +2,1] | +0,7 [−0,6; +2,1] | +0,7 [−0,6; +2,1] |
| GSM8K 7B sampling, seed 0 | −0,2 [−1,8; +1,3] | −0,7 [−2,2; +0,8] | −0,6 [−2,1; +0,9] | −0,6 [−2,1; +0,9] |
| MATH500 1,5B greedy | 0,0 [−4,0; +3,8] | +2,6 [−1,2; +6,4] | **+4,4 [+0,6; +8,2]** | **+4,0 [+0,2; +7,8]** |
| MATH500 1,5B sampling, seed 0 | +0,6 [−3,4; +4,6] | +2,0 [−1,8; +5,8] | **+5,4 [+1,6; +9,2]** | +2,8 [−1,0; +6,6] |
| MATH500 7B greedy | −2,8 [−6,4; +0,8] | −1,8 [−5,0; +1,4] | −2,8 [−5,6; 0,0] | **−4,0 [−7,0; −1,0]** |
| MATH500 7B sampling, seed 0 | −1,0 [−5,0; +3,0] | −0,6 [−4,0; +2,8] | +0,2 [−3,2; +3,6] | −0,4 [−3,6; +2,8] |

- **1,5B:** RPDI-EE16 hơn cắt cứng. Bằng chứng chắc nhất là GSM8K sampling 3 seed: hơn 1,8–1,9 điểm từ 2.048 token (p 0,002–0,003). Trên MATH500 mức chênh lớn hơn (tới 5,4 điểm ở 4.096), nhưng sau hiệu chỉnh Holm chỉ còn sampling ở 4.096 có ý nghĩa.
- **7B: không lặp lại.** Trên GSM8K hai cách tương đương trong biên 3 điểm. Trên MATH500 không ngân sách nào RPDI-EE16 hơn rõ; với greedy cắt cứng còn cao hơn 1,8–4,0 điểm. Ở 8.192 token greedy p = 0,0135, sau Holm cho 4 ngân sách là 0,054, nên cũng chưa kết luận là cắt cứng hơn.
- **So trực tiếp hai mô hình trên cùng 500 câu MATH500:** mức chênh (RPDI trừ cắt cứng) của 1,5B cao hơn của 7B ở cả 8 so sánh. KTC không chứa 0 ở 3 so sánh: 4.096 greedy 7,2 điểm [2,4; 12,2], 4.096 sampling 5,2 điểm [0,4; 10,2], 8.192 greedy 8,0 điểm [3,0; 13,2] (chưa hiệu chỉnh nhiều phép kiểm định).
- **Token:** trên 7B cắt cứng tốn ít hơn RPDI-EE16 ở mọi ô (11–14% trên GSM8K, 2–6% trên MATH500).

## 5. Kết luận dùng cho báo cáo

1. **Ở ngân sách chặt (1.024 token), dừng sớm vừa đúng hơn vừa tốn ít token hơn Standard**, trên cả hai mô hình, hai bộ dữ liệu và hai cách giải mã. Trên MATH500 lợi thế kéo tới 4.096 token.
2. **Khi nới ngân sách, lợi thế mất dần.** Ở 8.192 token với sampling, RPDI-EE16 đổi 1,4–4,6 điểm accuracy lấy khoảng 22–43% số token, trừ MATH500 1,5B là ngang nhau.
3. **Lợi ích riêng của tín hiệu entropy mới thấy trên 1,5B, không lặp lại trên 7B.** Không viết chung là "entropy có ích trên bài khó".

## 6. Hạn chế và việc còn thiếu

- Trên MATH500, RPDI-EE16 dừng ở trung vị khoảng 70 token, còn cắt cứng dùng 100. Chưa chạy cắt cứng N = 70, nên chưa tách được "nhờ entropy" khỏi "nhờ dừng sớm hơn".
- 7B và MATH500 sampling mới có 1 seed.
- W, λ, N không chỉnh cho 7B. Đây có thể là lý do entropy không hơn cắt cứng trên 7B, nhưng chưa kiểm tra.
- Hai mô hình cùng một họ (R1-Distill-Qwen), chưa thử họ khác và chưa dùng chat template.

## 7. File kết quả

`results/gsm8k_full_greedy`, `gsm8k_full_sampling_seeds` (và `_s0`, `_s1`, `_s2`), `gsm8k_7b_greedy`, `gsm8k_7b_sampling_s0`, `math500_16k`, `math500_sampling_s0`, `math500_7b_greedy`, `math500_7b_sampling_s0`: mỗi thư mục có `analysis.md`; số liệu theo từng câu ở `budgets.jsonl`.
