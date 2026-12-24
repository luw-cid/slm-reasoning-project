# Nghiên cứu 2 phương pháp mới nhằm nâng cao và tối ưu hóa năng lực suy luận chuỗi tư duy (Chain-of-Thought) trên mô hình ngôn ngữ nhỏ (Small Language Models)

Đồ án tốt nghiệp ngành Kỹ thuật phần mềm, Khoa Công nghệ thông tin, Trường Đại học Tôn Đức Thắng, 2026.

- **Sinh viên:** Phạm Tiến Lực, Nguyễn Hoàng Phúc
- **Giảng viên hướng dẫn:** ThS. Vũ Đình Hồng

## Đồ án làm gì

Mô hình suy luận nhỏ viết một đoạn suy nghĩ dài rồi mới đưa ra lời giải. Khi số token bị giới hạn, nhiều câu hết token lúc mô hình còn đang nghĩ. Đồ án thử hai cách khắc phục trên `DeepSeek-R1-Distill-Qwen-1.5B`:

| | Dừng sớm: RPDI-EE | Huấn luyện: RLVR |
|---|---|---|
| Ý tưởng | Theo dõi độ phân vân (entropy) khi mô hình đang nghĩ, tăng quá ngưỡng thì cho dừng để trả lời | Học tăng cường: lời giải đúng được thưởng, lời giải hết token khi chưa nghĩ xong được 0 điểm |
| Can thiệp lúc nào | Khi sinh câu trả lời | Trước khi sử dụng |
| Cần huấn luyện | Không | Có, khoảng 6 giờ trên một GPU T4 |
| Mã nguồn | [`method_c_rpdi_ee/`](method_c_rpdi_ee) | [`method_b_rlvr/`](method_b_rlvr) |

## Kết quả

### Bốn kịch bản, tối đa 768 token mỗi câu

1.219 câu kiểm tra GSM8K, mô hình 1,5B, giải mã tham lam (greedy). Bộ kiểm tra có 1.319 câu; 100 câu đầu đã dùng để chọn tham số nên không tính vào kết quả.

| Kịch bản | Chính xác (%) | Tăng (điểm) | Token suy nghĩ | Tổng token | Câu bị hết token (%) |
|---|---:|---:|---:|---:|---:|
| Mô hình gốc | 55,9 | | 420 | 580 | 41,8 |
| Dừng sớm (RPDI-EE) | 74,4 | +18,5 | 134 | 526 | 19,4 |
| Huấn luyện (RLVR) | 75,9 | +19,9 | 170 | 451 | 4,3 |
| Cả hai | 76,1 | +20,2 | 143 | 449 | 5,2 |
| Đối chứng: luôn dừng nghĩ ở token 100 | 72,6 | +16,7 | 99 | 519 | 19,0 |

Khoảng tin cậy 95% của mức tăng: RPDI-EE 15,8–21,1 điểm; RLVR 17,1–22,7 điểm. Mức tăng tính từ số chưa làm tròn.

### Khi cho phép nhiều token hơn

Độ chính xác (%), trong ngoặc là số token trung bình mỗi câu. Cùng 1.219 câu, giải mã tham lam.

| Kịch bản | 768 | 1.024 | 2.048 | 4.096 |
|---|---:|---:|---:|---:|
| Mô hình gốc | 55,9 (580) | 65,0 (670) | 77,7 (844) | 78,8 (1.069) |
| Dừng sớm (RPDI-EE) | 74,4 (526) | 79,1 (558) | 80,3 (604) | 80,4 (673) |
| Huấn luyện (RLVR) | 75,9 (451) | 76,9 (458) | 77,5 (467) | 77,6 (476) |
| Cả hai | 76,1 (449) | 77,5 (455) | 77,6 (460) | 77,6 (467) |

### Thử trên bài khó hơn và mô hình lớn hơn

Độ chính xác (%), tối đa 1.024 token, giải mã tham lam. Tham số giữ nguyên, không chỉnh lại. RLVR chưa được thử ở phần này.

| Dữ liệu, mô hình | Mô hình gốc | RPDI-EE | Luôn dừng ở token 100 |
|---|---:|---:|---:|
| GSM8K, 1,5B | 65,0 (670) | 79,1 (558) | 77,5 (547) |
| GSM8K, 7B | 85,9 (491) | 90,4 (440) | 89,6 (376) |
| MATH500, 1,5B | 10,2 (1.004) | 41,8 (910) | 41,8 (900) |
| MATH500, 7B | 11,8 (976) | 54,8 (806) | 57,6 (762) |

### Nhận xét

- Khi token bị giới hạn chặt, cả hai phương pháp đều giúp mô hình giải đúng nhiều hơn rõ rệt.
- Lợi ích chính đến từ việc chừa token cho lời giải: chỉ cần luôn dừng ở token 100 đã đạt 72,6%.
- Dùng cả hai cùng lúc không tốt hơn dùng riêng RLVR.
- Khi có nhiều token, lợi thế mất dần. Với giải mã lấy mẫu trên GSM8K, cả hai phương pháp thấp hơn mô hình gốc ở 4.096 token.
- So với cách dừng ở token 100, tín hiệu entropy có ích thêm trên mô hình 1,5B nhưng không lặp lại trên mô hình 7B.

### Hạn chế

- RLVR mới huấn luyện một lần với một seed, chỉ trên GSM8K và mô hình 1,5B.
- Hai mô hình đã thử thuộc cùng một họ.
- Chưa đo thời gian chạy và bộ nhớ khi triển khai thực tế.

Số liệu đầy đủ, gồm cả giải mã lấy mẫu: [kết quả RLVR](report/ket_qua_rlvr.md), [kết quả GSM8K, MATH500 và mô hình 7B](report/ket_qua_dot2.md). Lần chạy đầu trên 605 câu cho kết quả tương tự (52,2% lên 71,6%): [phân tích 605 câu](report/phan_tich_heldout.md).

## RPDI-EE hoạt động thế nào

$$\text{RPDI} = \frac{\text{entropy trung bình của } W \text{ token gần nhất}}{\text{entropy trung bình từ đầu đoạn suy nghĩ}}$$

Tại một dấu câu hoặc chỗ xuống dòng, nếu RPDI lớn hơn ngưỡng λ, chương trình chèn `</think>` để mô hình chuyển sang trả lời. Đồ án dùng W = 16 và λ = 1,5. Cấu hình của bài báo gốc (W = 512, λ = 2,0) không thể dừng trước token 1.024, nên không dùng được khi token bị giới hạn chặt.

## Cấu trúc thư mục

```
common/                    Dữ liệu, nạp mô hình, tách đáp số và chấm điểm
  data/                    GSM8K, MATH500, SVAMP đã chuẩn hóa
method_c_rpdi_ee/          Phương pháp dừng sớm
  vllm_engine/             Chạy trên vLLM và phân tích; tạo ra các kết quả ở trên
  ablation/                Chọn W và λ trên 100 câu đầu
  run_controls.py          Bản Transformers của lần chạy đầu và các đối chứng
method_b_rlvr/             Phương pháp huấn luyện: dữ liệu, hàm thưởng, GRPO + LoRA
combined/                  Bản thử đầu tiên của bốn kịch bản (100 câu, Transformers)
demo/, demo_colab.ipynb    Trang minh họa RPDI-EE và bản chạy trực tiếp trên Colab
tests/                     Kiểm thử, không cần GPU
results/                   Kết quả từng câu và bảng phân tích
report/                    Các bản tổng hợp kết quả
*.ipynb                    Sổ tay chạy trên Colab và Kaggle
```

## Chạy lại thí nghiệm

### Bằng sổ tay (khuyên dùng)

| Sổ tay | Nội dung | GPU đã dùng |
|---|---|---|
| [`rpdi_vllm_gsm8k_full_kaggle.ipynb`](rpdi_vllm_gsm8k_full_kaggle.ipynb) | Mô hình 1,5B trên toàn bộ GSM8K | T4 |
| [`train_grpo_colab.ipynb`](train_grpo_colab.ipynb) | Huấn luyện RLVR | T4 |
| [`rlvr_vllm_colab.ipynb`](rlvr_vllm_colab.ipynb) | Đánh giá mô hình sau huấn luyện | T4 |
| [`rpdi_vllm_ext2_kaggle.ipynb`](rpdi_vllm_ext2_kaggle.ipynb) | Mô hình 1,5B trên MATH500 | L4 |
| [`rpdi_vllm_7b_colab.ipynb`](rpdi_vllm_7b_colab.ipynb) | Mô hình 7B trên MATH500 hoặc GSM8K | L4 |

### Bằng dòng lệnh

```bash
git clone https://github.com/luw-cid/slm-reasoning-project.git
cd slm-reasoning-project
```

Phần chạy mô hình cần Linux, Python 3.12 và GPU NVIDIA. Huấn luyện và đánh giá dùng hai phiên bản `transformers` khác nhau, nên cài ở hai môi trường riêng.

**1. Mô hình gốc và RPDI-EE**

```bash
pip install "vllm==0.6.3.post1" "transformers==4.46.3"

python method_c_rpdi_ee/vllm_engine/run_vllm.py --dataset gsm8k --start 0 --end 1319 \
    --methods standard,rpdi_legacy:16:1.5,hardtrunc:100 \
    --max_tokens 8192 --budgets 512,768,1024,1536,2048,3072,4096,8192 \
    --output_dir outputs/gsm8k_full_greedy
```

Mỗi câu chỉ sinh một lần ở mức token lớn nhất; kết quả ở các mức nhỏ hơn có được bằng cách cắt ngắn chuỗi đã sinh. Muốn giải mã lấy mẫu, thêm `--temperature 0.6 --top_p 0.95 --sampling_seed 0`.

**2. Huấn luyện RLVR** (môi trường riêng)

```bash
pip install "trl==1.16.0" "peft==0.21.2" "transformers==5.20.2" "datasets==4.8.5" "bitsandbytes>=0.41.0" "accelerate>=0.26.0"

python method_b_rlvr/prepare_train_data.py --num_samples 400 --output_file outputs/gsm8k_train_400.json
python method_b_rlvr/train_grpo.py --data_file outputs/gsm8k_train_400.json \
    --num_generations 4 --batch_size 1 --gradient_accumulation_steps 4 \
    --learning_rate 1e-5 --max_completion_length 768 --epochs 1 \
    --lora_r 16 --lora_alpha 32 --probe_size 8 --probe_every 50 \
    --output_dir outputs/grpo_run1 --adapter_dir outputs/rlvr_adapter
```

**3. Đánh giá mô hình sau huấn luyện** (môi trường của bước 1)

```bash
python method_c_rpdi_ee/vllm_engine/run_vllm.py --adapter_dir outputs/grpo_run1/checkpoint-400 \
    --dataset gsm8k --start 0 --end 1319 --methods standard,rpdi_legacy:16:1.5,hardtrunc:100 \
    --max_tokens 8192 --budgets 512,768,1024,1536,2048,3072,4096,8192 \
    --output_dir outputs/gsm8k_rlvr_greedy
```

Không gộp LoRA vào trọng số 16 bit: phần lớn thay đổi đã học sẽ mất do làm tròn. Trọng số LoRA không có trong kho vì dung lượng lớn, cần huấn luyện lại bằng bước 2.

**4. Tính lại bảng kết quả từ dữ liệu có sẵn** (không cần GPU)

```bash
python method_c_rpdi_ee/vllm_engine/analyze_budgets.py \
    --budgets_file results/gsm8k_full_greedy/budgets.jsonl results/gsm8k_rlvr_greedy/budgets.jsonl \
    --min_id 100 --delta 3 \
    --compare rpdi_legacy_W16_l1.5@768:standard@768 rlvr_standard@768:standard@768 \
    --output_md bang_ket_qua.md --output_json bang_ket_qua.json
```

**5. Kiểm thử** (không cần GPU)

```bash
pip install pytest
python -m pytest tests -q
```

## Đọc thư mục `results/`

Mỗi lần chạy có `analysis.md` (bảng tổng hợp), `budgets.jsonl` (kết quả từng câu ở từng mức token) và `run_info.json` (GPU, phiên bản thư viện, tham số). Chuỗi token gốc `raw.jsonl` quá lớn nên không đưa lên.

| Tên trong tệp kết quả | Nghĩa |
|---|---|
| `standard` | Mô hình tự suy nghĩ, không can thiệp |
| `rpdi_legacy_W16_l1.5` | RPDI-EE với W = 16, λ = 1,5 |
| `hardtrunc_N100` | Luôn dừng nghĩ ở token 100 |
| Tiền tố `rlvr_` | Mô hình sau huấn luyện RLVR |

| Thư mục | Nội dung |
|---|---|
| [`gsm8k_full_greedy`](results/gsm8k_full_greedy), [`gsm8k_full_sampling_seeds`](results/gsm8k_full_sampling_seeds) | 1,5B, toàn bộ GSM8K, giải mã tham lam và lấy mẫu 3 seed |
| [`gsm8k_rlvr_greedy`](results/gsm8k_rlvr_greedy), [`gsm8k_rlvr_sampling_s0`](results/gsm8k_rlvr_sampling_s0) | Mô hình sau huấn luyện RLVR |
| [`gsm8k_7b_greedy`](results/gsm8k_7b_greedy), [`math500_7b_greedy`](results/math500_7b_greedy) | Mô hình 7B |
| [`math500_16k`](results/math500_16k) | 1,5B trên MATH500 |
| [`grpo_run1`](results/grpo_run1) | Nhật ký huấn luyện RLVR |

## Tài liệu tham khảo

- Guan và cộng sự (2026). *Mitigating overthinking in large reasoning language models via reasoning path deviation monitoring.* [arXiv:2603.14251](https://arxiv.org/abs/2603.14251) (RPDI-EE)
- Shao và cộng sự (2024). *DeepSeekMath: Pushing the limits of mathematical reasoning in open language models.* [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) (GRPO)
- Hu và cộng sự (2022). *LoRA: Low-rank adaptation of large language models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Cobbe và cộng sự (2021). *Training verifiers to solve math word problems.* [arXiv:2110.14168](https://arxiv.org/abs/2110.14168) (GSM8K)
- Lightman và cộng sự (2024). *Let's verify step by step.* [arXiv:2305.20050](https://arxiv.org/abs/2305.20050) (MATH500)
