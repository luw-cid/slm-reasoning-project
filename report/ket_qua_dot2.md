# Thí nghiệm bổ sung đợt 2 (20/12/2026): sampling 3 seed, MATH500 tới 16k token

Mô hình DeepSeek-R1-Distill-Qwen-1.5B, vLLM 0.6.3, fp16. RPDI-EE16 = `rpdi_legacy` W = 16, λ = 1,5 (chọn trên 100 câu dev GSM8K, **không chỉnh lại**); cắt cứng = dừng suy nghĩ ở token 100. Mỗi (câu, phương pháp) sinh một lần tới 16.384 token, các ngân sách nhỏ hơn suy ra bằng cắt ngắn. Biên δ = 3 điểm (chốt trước). Sampling: T = 0,6, top-p = 0,95, seed riêng cho từng câu.

Kết quả chi tiết: `results/gsm8k_500_sampling_seeds/analysis.md`, `results/math500_16k/analysis.md`, `results/math500_sampling_s0/analysis.md`.

Phần cứng: seed 0 của GSM8K sampling và MATH500 ≤ 4.096 (đợt 1) chạy trên T4; mọi lần chạy đợt 2 chạy trên L4. MATH500 greedy ở 4.096 token khớp giữa hai GPU trong khoảng 1 điểm (RPDI-EE16 67,0 / 67,0; Standard 60,0 / 60,4; cắt cứng 63,6 / 62,6).

## 1. GSM8K có sampling, gộp 3 seed (500 câu held-out, id 100–599)

Accuracy trung bình 3 seed (± độ lệch chuẩn giữa seed):

| Ngân sách | 768 | 1.024 | 2.048 | 4.096 | 16.384 |
|---|---|---|---|---|---|
| Standard | 52,9 ± 1,9 | 61,4 ± 0,2 | 77,9 ± 1,1 | 81,9 ± 0,6 | 83,1 ± 0,6 |
| RPDI-EE16 | 73,0 ± 1,1 | 78,4 ± 2,3 | 80,3 ± 1,8 | 80,9 ± 1,9 | 81,2 ± 1,5 |
| Cắt cứng N = 100 | 72,0 ± 1,0 | 77,1 ± 0,9 | 78,9 ± 1,1 | 79,4 ± 1,4 | 79,5 ± 1,3 |

So sánh theo cặp (bootstrap theo câu, gộp seed):

| So sánh | Δ (điểm) | KTC 95% | p | Δ từng seed |
|---|---|---|---|---|
| RPDI@768 vs Standard@768 | +20,1 | [+17,2; +23,1] | < 0,001 | +21,0 / +16,8 / +22,6 |
| RPDI@1024 vs Standard@1024 | +17,0 | [+14,4; +19,7] | < 0,001 | +16,8 / +15,0 / +19,2 |
| Cắt cứng@1024 vs RPDI@1024 | −1,3 | [−3,1; +0,5] | 0,17 | −2,0 / +1,8 / −3,8 |
| **RPDI@1024 vs Standard@16384** | **−4,7** | **[−6,5; −2,9]** | **< 0,001** | −4,2 / −7,0 / −2,8 |
| RPDI@2048 vs Standard@16384 | −2,8 | [−4,4; −1,1] | 0,001 | |
| RPDI@16384 vs Standard@16384 | −1,9 | [−3,4; −0,3] | 0,02 | |

**Kết luận:**
- Lợi ích ở ngân sách thấp rất bền: +17 đến +20 điểm, cả 3 seed.
- Cắt cứng tương đương RPDI-EE16 trong ±3 điểm (giống greedy).
- Kết luận "RPDI-EE16@1.024 không kém Standard@16k" của bài báo **chỉ đúng với greedy**: với sampling, kém 4,7 điểm, xác nhận ở cả 3 seed. Lý do: sampling gần như xoá vòng lặp (Standard chạm trần 16k ở 0,6% so với 10,6% khi greedy), nên mốc 16k mạnh hơn.

## 2. MATH500 greedy, tới 16.384 token

| Ngân sách | 1.024 | 2.048 | 4.096 | 8.192 | 16.384 |
|---|---|---|---|---|---|
| Standard | 10,2 | 41,4 | 60,4 | 64,4 | 65,2 |
| RPDI-EE16 | 41,8 | 59,2 | 67,0 | 69,4 | 69,6 |
| Cắt cứng N = 100 | 41,8 | 56,6 | 62,6 | 65,4 | 65,8 |

- Standard chạm trần 16k ở 29% số bài (vòng lặp greedy).
- RPDI@4096 vs Standard@16384: +1,8 [−2,0; +5,6], **không kém hơn** với 32% số token. RPDI@8192: +4,2 [+0,4; +8,0], hơn.
- Cắt cứng vs RPDI: −2,6 (2k), **−4,4 (4k, p = 0,03)**, −4,0 (8k, p = 0,05), −3,8 (16k, p = 0,07).

## 3. MATH500 có sampling (seed 0), tới 16.384 token

| Ngân sách | 1.024 | 2.048 | 4.096 | 8.192 | 16.384 |
|---|---|---|---|---|---|
| Standard | 5,6 | 37,4 | 61,8 | 72,2 | 79,4 |
| RPDI-EE16 | 37,2 | 57,0 | 68,2 | 73,2 | 77,2 |
| Cắt cứng N = 100 | 36,6 | 55,0 | 62,8 | 70,4 | 73,2 |

- Vòng lặp gần như biến mất (Standard chạm trần 16k ở 7,4%), Standard@16k mạnh hơn hẳn greedy (79,4 so với 65,2).
- Cùng ngân sách: RPDI hơn Standard +31,6 (1k), +19,6 (2k), +6,4 (4k); ở 8k ngang nhau (+1,0).
- So với Standard@16k: RPDI@4096 −11,2, RPDI@8192 −6,2, RPDI@16384 −2,2 (n.s.). Không có điểm nào "không kém hơn" ở ngân sách thấp.
- Cắt cứng vs RPDI: −2,0 (2k), **−5,4 (4k, p = 0,006)**, −2,8 (8k), **−4,0 (16k, p = 0,035)**.

## 4. Tổng hợp ba phát hiện

1. **Ở ngân sách chặt, dừng sớm giúp rất nhiều, bất kể cách giải mã và bộ dữ liệu**: +17–20 điểm trên GSM8K ở 768–1.024 token, +31,6 điểm trên MATH500 ở 1.024 token, cả greedy lẫn sampling.
2. **"Ngang sinh tự do với ít token hơn" chỉ đúng với greedy**, vì greedy hay lặp làm Standard ở ngân sách dài yếu đi. Với sampling, Standard không giới hạn hơn RPDI-EE16@1.024 khoảng 4,7 điểm (GSM8K), và hơn RPDI-EE16@4.096 khoảng 11 điểm (MATH500).
3. **Tín hiệu entropy bắt đầu có ích trên bài khó**:
   - Trên GSM8K, cắt cứng tương đương RPDI-EE16 (greedy và 3 seed sampling).
   - Trên MATH500, ở mọi ngân sách ≥ 2.048, RPDI-EE16 đều hơn cắt cứng (8/8 so sánh cùng chiều), lớn nhất 4–5 điểm ở 4.096 token.
   - Lưu ý thống kê: chỉ một so sánh, sampling ở 4.096 token (p = 0,006), còn có ý nghĩa sau hiệu chỉnh Holm cho 4 ngân sách. Đây là bằng chứng sơ bộ, nhất quán nhưng cần thêm seed để khẳng định.

## 5. Việc nên làm tiếp (cho báo cáo dự án)

- MATH500 sampling thêm 1–2 seed để khẳng định ưu thế của RPDI-EE16 so với cắt cứng.
- Mô hình thứ hai (Qwen3-1.7B, cần vLLM ≥ 0.8.5) và chạy với chat template.
