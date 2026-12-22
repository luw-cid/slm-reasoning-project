# Tài liệu bàn giao để viết report đồ án

Tổng hợp ngày 22/12/2026. Tài liệu này gom đủ số liệu, công thức, hình, bảng, dàn ý và lưu ý để viết report tối thiểu 100 trang. Đây là nguyên liệu, chưa phải bản report.

## A. Đọc phần này trước

### A.1. Report nói về điều gì

Đề tài nghiên cứu hai cách giúp mô hình suy luận nhỏ (1,5 tỷ tham số) trả lời đúng khi chỉ được sinh ít token:

- **Phương pháp 1, RPDI-EE (can thiệp lúc suy luận):** theo dõi entropy trong khối `<think>`, khi entropy cục bộ tăng vọt so với trung bình cả chuỗi thì ép đóng `</think>` để mô hình chuyển sang viết lời giải. Không cần huấn luyện.
- **Phương pháp 2, RLVR (can thiệp lúc huấn luyện):** dùng học tăng cường GRPO + LoRA với phần thưởng kiểm chứng được, để mô hình tự học cách suy nghĩ gọn trong ngân sách.
- **Kết hợp:** ma trận 4 kịch bản (có hoặc không huấn luyện × có hoặc không RPDI-EE).

> **Tình trạng hai phương pháp.** Phương pháp 1 (RPDI-EE) đã thực nghiệm đầy đủ và là toàn bộ nội dung bài báo của nhóm. **Phương pháp 2 (RLVR) không có trong bài báo và chưa có thực nghiệm hoàn chỉnh**: repo chỉ có mã nguồn, một lần huấn luyện thử dừng giữa chừng và một phần đánh giá dở dang. Report không được trình bày phương pháp 2 như đã có kết quả.

### A.2. Bốn kết quả chính (đều thuộc phương pháp 1)

| # | Kết quả | Con số | Mức chắc chắn |
|---|---|---|---|
| 1 | Ở ngân sách hẹp, dừng sớm tăng accuracy rất mạnh | GSM8K 768 token, 605 câu held-out: 52,2% → 71,6% (+19,3 điểm, p ≈ 2×10^−21) | Cao: lặp lại trên 2 pipeline, 2 kiểu giải mã, 2 bộ dữ liệu |
| 2 | Mức tăng đến từ việc nhường token cho pha trả lời | Nhóm Standard cạn ngân sách: 21,2% → 63,2%. Nhóm tự kết thúc: 80,4% → 79,2% | Cao |
| 3 | Trên GSM8K, tín hiệu entropy không hơn cắt cố định một cách đo được | 1.024 token: RPDI-EE 80,0; cắt cứng N=100 79,4; ngẫu nhiên khớp tỷ lệ 78,2 | Cao trong phạm vi sai số ±3 điểm |
| 4 | Trên MATH500, RPDI-EE nhỉnh hơn cắt cứng từ 2.048 token trở lên | +2,0 đến +5,4 điểm ở 8/8 phép so; chỉ 1 phép còn ý nghĩa sau Holm | Sơ bộ |

### A.3. Việc còn thiếu, cần chốt trước khi viết

Đây là các mục tôi không thể tự điền từ dữ liệu trong repo.

| Ưu tiên | Còn thiếu | Ảnh hưởng | Ai xử lý |
|---|---|---|---|
| 1 | **Phương pháp 2 chưa có thực nghiệm hoàn chỉnh.** Chốt một trong ba hướng ở mục C.1: chạy cho xong, chỉ trình bày thiết kế, hoặc bỏ | Chương 7, mục tiêu, kết luận, và chữ "2 phương pháp" trong tên đề tài | Nhóm và giảng viên hướng dẫn |
| 2 | Nếu chạy cho xong: lần huấn luyện thử dừng ở checkpoint-300 trên kế hoạch 400 bước, đánh giá mới có 45/200 câu đủ ba cách chạy | Chương 7 | Người có GPU (mục G.3) |
| 3 | Mẫu report của khoa: bìa, lề, cỡ chữ, quy cách trích dẫn, thứ tự chương | Định dạng, và số trang thực tế | Hỏi giảng viên hoặc văn phòng khoa |
| 4 | Tên giảng viên hướng dẫn: `context.txt` ghi "Thầy Vũ Hồng", bài báo ghi "Vũ Đình Hồng" | Trang bìa, lời cảm ơn | Nhóm xác nhận |
| 5 | Lời cảm ơn, lời cam đoan, phân công công việc từng thành viên | Phần đầu report | Nhóm tự viết |
| 6 | Đối chiếu số liệu tài liệu tham khảo với PDF gốc | Chương 3 | Người viết Chương 3 |

### A.4. Trong gói có gì

| File | Dùng để làm gì |
|---|---|
| `TAI_LIEU_BAN_GIAO.docx`, `.md` | Tài liệu này |
| `so_lieu.xlsx` | 31 bảng số liệu, mỗi sheet một bảng kèm nguồn, dán thẳng vào report hoặc vẽ lại |
| `hinh/` | 16 hình PNG 220 dpi, nhãn tiếng Việt |
| `vi_du_dinh_tinh.md` | 5 câu hỏi kèm nguyên văn output, cho phần phân tích lỗi và phụ lục |
| `tools/` | Script sinh lại bảng, hình và tài liệu này |
| `nguon/` (chỉ có trong file zip) | Bản nháp Chương 4 cũ, tổng quan tài liệu, các báo cáo thí nghiệm, bài báo tiếng Việt và tiếng Anh |

> Mọi số trong các bảng có dòng "Nguồn" được sinh bằng script từ dữ liệu trong `results/` và `report/grpo_run1/`, không chép tay từ báo cáo cũ (đa số tính lại từ kết quả từng câu; lưới mô phỏng và bảng RPDI lớn nhất lấy từ file tổng hợp có sẵn). Các bảng không có dòng "Nguồn" là phần tổng hợp hoặc trích từ báo cáo đã ghi tên. Khi số ở đây khác số trong báo cáo cũ, dùng số ở đây.

## B. Thông tin chung của đề tài

| Mục | Nội dung |
|---|---|
| Tên đề tài | Nghiên cứu 2 phương pháp mới nhằm nâng cao và tối ưu hóa năng lực suy luận chuỗi tư duy (Chain-of-Thought) trên mô hình ngôn ngữ nhỏ (Small Language Models) |
| Loại hình | Đồ án tốt nghiệp đại học, 6 tín chỉ |
| Sinh viên | Phạm Tiến Lực, Nguyễn Hoàng Phúc |
| Đơn vị | Khoa Công nghệ thông tin, Trường Đại học Tôn Đức Thắng |
| Giảng viên hướng dẫn | Cần xác nhận cách ghi tên (xem A.3) |
| Mô hình | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` |
| Dữ liệu | GSM8K (chính), MATH500 (mở rộng); SVAMP đã chuẩn bị nhưng chưa chạy |
| Mã nguồn | `github.com/luw-cid/slm-reasoning-project`, khoảng 7.500 dòng Python, 60 unit test chạy trên CPU (đều qua ngày 22/12/2026) |

**Về chữ "mới" trong tên đề tài.** Cả hai phương pháp đều có tiền lệ: RPDI-EE là của Guan và cộng sự (2026), GRPO trên mô hình 1,5B đã có nhiều công trình. Trong report nên định nghĩa "mới" là *mới được đề xuất gần đây trong cộng đồng*, còn đóng góp của nhóm là phần liệt kê ở B.2.

### B.1. Câu hỏi nghiên cứu

1. Khi ngân sách chỉ khoảng một nghìn token, dừng sớm không cần huấn luyện có giúp mô hình 1,5B không, và giúp bao nhiêu?
2. Lợi ích đó đến từ đâu: từ tín hiệu entropy chọn đúng chỗ dừng, hay chỉ từ việc dừng?
3. Cấu hình của bài gốc có dùng được trong chế độ ngân sách hẹp không?
4. Kết luận có giữ nguyên khi đổi cách giải mã (greedy, sampling) và đổi độ khó bài toán không?
5. Sau khi huấn luyện GRPO trong ngân sách hẹp, dừng sớm từ bên ngoài còn cần thiết không? (*Phương pháp 2: chỉ giữ câu hỏi này nếu chạy xong thực nghiệm; nếu không, chuyển sang hướng phát triển.*)

### B.2. Đóng góp được phép nêu

1. Đánh giá có đối chứng RPDI-EE ở ngân sách 512 đến 16.384 token trên mô hình 1,5B, có tập phát triển tách riêng, khoảng tin cậy và kiểm định cặp.
2. Chỉ ra cấu hình gốc W=512, λ=2,0 không kích hoạt lần nào trên GSM8K với mô hình này, kèm giải thích (RPDI lớn nhất ở mọi vị trí là 1,58).
3. Bộ đối chứng tách riêng "dừng ở đâu" và "có dừng hay không": cắt cứng, ngẫu nhiên, ngẫu nhiên khớp tỷ lệ. Bài RPDI-EE gốc không có các đối chứng này.
4. Phân tách cơ chế theo trạng thái cạn ngân sách và theo vòng lặp.
5. Kiểm tra độ bền: lấy mẫu 3 seed trên GSM8K, MATH500 với hai cách giải mã.

Phương pháp 2 hiện **không** tạo ra đóng góp nào được phép nêu. Nếu chỉ trình bày thiết kế thì ghi là "đề xuất thiết kế và mã nguồn cho khung kết hợp", không ghi là kết quả.

## C. Dàn ý và phân bổ trang

Tổng phần nội dung chính khoảng 118 trang, chưa tính phần đầu và phụ lục, với phương pháp 2 ở mức "thiết kế và chạy thử". Nếu quy định 100 trang chỉ đếm nội dung chính thì vẫn đủ. Số trang ước lượng với chữ 13, giãn dòng 1,5, khổ A4; mẫu của khoa khác đi thì tính lại.

| Phần | Nội dung | Trang | Nguyên liệu trong tài liệu này | Tình trạng |
|---|---|---|---|---|
| Đầu | Bìa, lời cảm ơn, cam đoan, tóm tắt Việt và Anh, mục lục, danh mục hình, bảng, viết tắt | 10–12 | D.0 | Nhóm viết |
| 1 | Giới thiệu | 9 | D.1 | Đủ |
| 2 | Cơ sở lý thuyết | 22 | D.2 | Đủ ý và công thức, cần triển khai |
| 3 | Công trình liên quan | 14 | D.3, `nguon/tong_quan_tai_lieu_nhanh_c.md` | Đủ, cần kiểm tra PDF |
| 4 | Phương pháp và hiện thực | 21 | D.4 | Đủ |
| 5 | Thiết lập thực nghiệm | 10 | D.5 | Đủ |
| 6 | Kết quả RPDI-EE | 26 | D.6 | Đủ |
| 7 | RLVR: thiết kế và chạy thử | 8 | D.7 | **Chưa có thực nghiệm hoàn chỉnh, không có trong bài báo** |
| 8 | Thảo luận | 5 | D.8 | Đủ |
| 9 | Kết luận và hướng phát triển | 3 | D.9 | Đủ, trừ phần RLVR |
| | **Cộng nội dung chính** | **118** | | |
| Cuối | Tài liệu tham khảo | 4–5 | E | Đủ, cần kiểm tra |
| Phụ lục | Bảng đầy đủ, ví dụ, mã nguồn, hướng dẫn chạy | 15–20 | F | Đủ |

### C.1. Ba hướng xử lý phương pháp 2

| Hướng | Việc phải làm | Trang nội dung chính | Rủi ro |
|---|---|---|---|
| (a) Chạy cho xong | Huấn luyện nốt hoặc chốt ở bước 300; đánh giá đủ 200 câu (G.3) | Khoảng 121 | Cần GPU và thời gian |
| (b) Trình bày thiết kế và lần chạy thử, **không kết luận** (dàn ý này đang theo hướng này) | Viết Chương 7 theo D.7, ghi rõ chưa hoàn thành | Khoảng 118 | Phải giải thích với hội đồng vì sao tên đề tài có 2 phương pháp |
| (c) Bỏ hẳn | Bỏ các mục 2.6, 2.7, 3.5, 4.7, 4.8 và Chương 7 (21 trang) | Khoảng 97 | Lệch tên đề tài, cần giảng viên đồng ý; phải viết thêm vài trang ở Chương 2 và 6 |

### C.2. Chia việc

**Cách chia việc gợi ý cho 2 người.** Người 1: Chương 2, 3, 7. Người 2: Chương 4, 5, 6. Chương 1, 8, 9 viết chung sau cùng. Lý do: Chương 4 đến 6 dùng chung ký hiệu và bảng, còn Chương 2, 3, 7 cùng xoay quanh lý thuyết và RLVR.

**Để đủ trang mà không loãng**, ưu tiên theo thứ tự: chứng minh và ví dụ tính tay cho công thức; hình minh họa; phân tích từng bảng (mỗi bảng ít nhất một đoạn nêu điều đọc được, một đoạn giải thích); ví dụ output thật. Không kéo dài bằng cách lặp lại kết quả ở nhiều chương.

## D. Nguyên liệu cho từng chương

### D.0. Phần đầu

**Tóm tắt (có thể dùng gần nguyên văn; viết theo hướng b ở mục C.1).** Mô hình ngôn ngữ suy luận viết một chuỗi suy nghĩ dài trước khi trả lời. Khi ngân sách token hẹp, mô hình nhỏ thường dùng hết ngân sách trước khi viết được đáp án. Đồ án xem xét hai cách xử lý vấn đề này trên DeepSeek-R1-Distill-Qwen-1.5B: dừng sớm dựa trên entropy lúc suy luận (RPDI-EE), được thực nghiệm đầy đủ, và học tăng cường với phần thưởng kiểm chứng được (RLVR), ở mức thiết kế và chạy thử. Với ngân sách 768 token, RPDI-EE đã chỉnh lại tham số nâng độ chính xác trên 605 câu GSM8K held-out từ 52,2% lên 71,6%. Với giải mã greedy, phương pháp ở 1.024 token không kém hơn sinh tự do ở 16.384 token trong biên 3 điểm, trong khi chỉ dùng 23% số token; kết luận này không còn đúng khi giải mã có lấy mẫu. Các đối chứng cắt cố định và dừng ngẫu nhiên cho thấy trên GSM8K mức tăng đến từ việc chuyển token từ pha suy nghĩ sang pha trả lời, không phải từ tín hiệu entropy; trên MATH500 có dấu hiệu sơ bộ rằng tín hiệu entropy có ích thêm. Với RLVR, đồ án trình bày thiết kế phần thưởng, quy trình huấn luyện GRPO + LoRA và khung đánh giá kết hợp; việc đánh giá đầy đủ được để cho giai đoạn sau.

**Danh mục viết tắt.**

| Viết tắt | Đầy đủ | Nghĩa dùng trong report |
|---|---|---|
| CoT | Chain-of-Thought | Chuỗi suy nghĩ từng bước |
| SLM, LLM | Small, Large Language Model | Mô hình ngôn ngữ nhỏ, lớn |
| RPDI | Reasoning Path Deviation Index | Chỉ số lệch hướng suy luận |
| EE | Early Exit | Dừng sớm pha suy nghĩ |
| LTF, GTF | Local, Global Thinking Fluctuation | Entropy trung bình cục bộ, toàn cục |
| RLVR | Reinforcement Learning with Verifiable Rewards | Học tăng cường với phần thưởng kiểm chứng được |
| GRPO | Group Relative Policy Optimization | Thuật toán học tăng cường dùng trong đồ án |
| PPO | Proximal Policy Optimization | Thuật toán tiền thân của GRPO |
| LoRA | Low-Rank Adaptation | Tinh chỉnh bằng ma trận hạng thấp |
| KTC | Khoảng tin cậy | Confidence interval |
| TOST | Two One-Sided Tests | Kiểm định tương đương |
| ĐLC, TB | Độ lệch chuẩn, trung bình | |

### D.1. Chương 1: Giới thiệu (9 trang)

| Mục | Nội dung cần viết | Trang |
|---|---|---|
| 1.1 Bối cảnh | Mô hình suy luận (o1, DeepSeek-R1) viết khối `<think>`; vì sao SLM quan trọng (chạy cục bộ, chi phí, riêng tư) | 2 |
| 1.2 Vấn đề | Overthinking và cạn ngân sách. Số liệu mở bài: 47,6% trong 605 câu held-out dùng hết 768 token, accuracy chỉ 52,2% | 2 |
| 1.3 Mục tiêu và câu hỏi nghiên cứu | Lấy từ B.1 | 1 |
| 1.4 Phạm vi | Một mô hình, toán bằng tiếng Anh, 512 đến 16.384 token, T4 và L4 | 1 |
| 1.5 Đóng góp | Lấy từ B.2 | 1 |
| 1.6 Ý nghĩa khoa học và thực tiễn | Mốc cắt cố định rẻ, dễ triển khai; bài học về đối chứng khi đánh giá phương pháp thích nghi | 1 |
| 1.7 Bố cục report | | 1 |

**Ví dụ mở bài tốt nhất: câu id 125** (`vi_du_dinh_tinh.md`). Standard đã tìm ra đáp án 10 ngay trong phần nháp nhưng tiếp tục tự nghi ngờ cho đến hết 768 token và bị chấm sai. RPDI-EE dừng sau 48 token suy nghĩ, dùng tổng cộng 473 token và trả lời đúng.

{{hinh:h01_tong_quan_4_kich_ban|Tổng quan hai phương pháp và bốn kịch bản đánh giá (KB: kịch bản, PP: phương pháp)}}

### D.2. Chương 2: Cơ sở lý thuyết (22 trang)

Công thức viết dạng LaTeX, mỗi dòng một công thức. Trong Word: Insert → Equation → chọn chế độ LaTeX rồi dán.

#### 2.1. Mô hình ngôn ngữ và Transformer (4 trang)

Mô hình tự hồi quy, tokenization, self-attention, giải mã từng token, KV-cache (cần cho phần hiện thực: mỗi token chỉ tốn một lượt forward).

```latex
p(y_{1:T}\mid x)=\prod_{t=1}^{T} p_\theta(y_t\mid x, y_{<t})
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

#### 2.2. Chain-of-Thought và mô hình suy luận (3 trang)

CoT prompting (Wei và cộng sự, 2022); mô hình suy luận huấn luyện bằng RL (DeepSeek-R1); chưng cất sang mô hình nhỏ. Cấu trúc output gồm hai pha: *pha suy nghĩ* trong `<think>…</think>` và *pha trả lời* sau đó. Đặt ký hiệu ở đây và dùng thống nhất: ngân sách B là **tổng** số token sinh ra của cả hai pha.

#### 2.3. Overthinking và ngân sách token (2 trang)

Overthinking là tiếp tục suy nghĩ khi đã đủ thông tin để trả lời. Gọi T_think, T_ans là số token mỗi pha. Câu bị *cạn ngân sách* khi:

```latex
T_{\text{think}} + T_{\text{ans}} \ge B
```

Hệ quả dùng xuyên suốt report: với B cố định, mỗi token bớt ở pha suy nghĩ là một token thêm cho pha trả lời. Đây là lý do cắt thô cũng có tác dụng.

#### 2.4. Chiến lược giải mã (2 trang)

Greedy; sampling với nhiệt độ T và top-p. Nêu hiện tượng lặp khi greedy hoặc nhiệt độ thấp (Pipis và cộng sự, 2025). Số liệu của đồ án minh họa ngay: trên GSM8K, Standard ở 16.384 token không đóng được khối suy nghĩ ở 53/500 câu khi greedy, còn khi sampling chỉ 3, 5 và 8 câu ở ba seed.

```latex
p_T(v)=\frac{\exp(z_v/T)}{\sum_u \exp(z_u/T)}
```

#### 2.5. Entropy và độ bất định (2 trang)

```latex
H_i=-\sum_{v\in V} p_i(v)\ln p_i(v),\qquad 0\le H_i\le \ln|V|
```

Đơn vị là nat (logarit tự nhiên). Ví dụ tính tay: phân phối (0,97; 0,01; 0,01; 0,01) có H ≈ 0,17 nat; phân phối đều trên 4 token có H = ln 4 ≈ 1,39 nat. Lưu ý: entropy cao nghĩa là mô hình *không chắc token kế tiếp*, không đồng nghĩa với suy luận sai.

#### 2.6. Học tăng cường, PPO và GRPO (4 trang)

Trình bày theo thứ tự: chính sách và phần thưởng → policy gradient → PPO cần mô hình giá trị → GRPO bỏ mô hình giá trị bằng cách so sánh trong nhóm G lời giải của cùng câu hỏi.

```latex
\hat A_{j}=\frac{r_j-\mathrm{mean}(r_{1:G})}{\mathrm{std}(r_{1:G})+\epsilon}
\mathcal{L}=-\mathbb{E}\Big[\min\big(\rho_{j,t}\hat A_j,\ \mathrm{clip}(\rho_{j,t},1-\varepsilon,1+\varepsilon)\hat A_j\big)\Big]+\beta\,D_{KL}(\pi_\theta\|\pi_{ref}),\quad \rho_{j,t}=\frac{\pi_\theta(y_{j,t})}{\pi_{old}(y_{j,t})}
```

Điểm cần nhấn mạnh vì nó giải thích nhật ký huấn luyện: **nếu cả nhóm nhận cùng phần thưởng thì lợi thế bằng 0 và không có gradient.** Trong lần huấn luyện thử (run1), trung bình 55% số nhóm rơi vào trường hợp này.

*Lưu ý:* script không đặt hệ số β. Trước khi viết "có" hoặc "không có" số hạng KL, kiểm tra giá trị mặc định của TRL 1.16.0.

#### 2.7. RLVR và LoRA (2 trang)

RLVR: phần thưởng do quy tắc kiểm chứng được tính ra (so khớp đáp số), không cần mô hình chấm điểm. LoRA:

```latex
W' = W + \frac{\alpha}{r}BA,\qquad A\in\mathbb{R}^{r\times d_{in}},\ B\in\mathbb{R}^{d_{out}\times r}
```

Trong đồ án r = 16, α = 32, nên hệ số nhân là 2.

#### 2.8. Phương pháp thống kê (3 trang)

Nên viết kỹ, đây là điểm mạnh của đồ án so với các bài cùng hướng.

```latex
\text{Wilson: }\ \frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}
\text{McNemar: }\ p=\min\Big(1,\ 2\sum_{k=0}^{\min(b,c)}\binom{b+c}{k}2^{-(b+c)}\Big)
```

- **McNemar:** b, c là số câu chỉ một trong hai phương pháp đúng. Ví dụ tính tay với kết quả chính: b = 141, c = 24, p = 2,4×10^−21.
- **Bootstrap theo cặp:** lấy mẫu lại câu hỏi 10.000 lần, lấy phân vị 2,5 và 97,5 của chênh lệch.
- **Không kém hơn:** cận dưới KTC 95% của Δ lớn hơn −δ, với δ = 3 điểm chốt trước khi chạy. **Tương đương (TOST):** KTC 90% nằm trọn trong (−δ; +δ).
- **Holm:** hiệu chỉnh khi làm nhiều phép so cùng lúc.
- **Gộp seed:** lấy trung bình đúng/sai theo từng câu qua 3 seed rồi bootstrap theo câu hỏi, vì 3 kết quả của cùng một câu không độc lập.

### D.3. Chương 3: Công trình liên quan (14 trang)

Nguồn đầy đủ: `nguon/tong_quan_tai_lieu_nhanh_c.md` (30 bài chia 5 nhóm, 10 khoảng trống, 9 bài bổ sung). Dưới đây là phần cô đọng.

| Mục | Bài chính | Điều cần rút ra | Trang |
|---|---|---|---|
| 3.1 Dừng sớm thích nghi | RPDI-EE, DEER, Dynasor, Answer Convergence, FlashThink, EAT, probe hidden state, REFRAIN, DeepConf | Theo dõi tín hiệu rồi dừng; đều đánh giá ở 8k đến 130k token | 4 |
| 3.2 Cắt cố định, kiểm soát ngân sách | s1, NoThinking, ThinkLess, Elastic Reasoning, TALE, Chain of Draft | Cắt thô là mốc mạnh, phương pháp thích nghi phải so với nó | 3 |
| 3.3 Can thiệp giải mã, hidden state | SEAL, Overclocking, NoWait, TIP, EM-INF | SEAL thử trên chính 1.5B: GSM8K 74,1 → 82,0 | 2 |
| 3.4 Overthinking và vòng lặp ở mô hình nhỏ | Chen, Su, Wu, Pipis | Câu sai thường dài hơn câu đúng; mô hình nhỏ có thể cần CoT dài hơn | 2 |
| 3.5 RL kiểm soát độ dài trên 1.5B | L1, ThinkPrune, Elastic Reasoning, Tina, DeepScaleR, ShorterBetter, LASER, DAST | GRPO/LoRA trên 1.5B **đã có**; phần mới chỉ là tương tác với dừng sớm | 2 |
| 3.6 Khoảng trống và định vị | Bảng định vị bên dưới | | 1 |

**Số liệu của bài RPDI-EE gốc** (đã đối chiếu PDF): W = 512, λ = 2,0, chọn từ ablation trên mô hình 32B; ngân sách ít nhất 8.192, chủ yếu 16.384 token. Mô hình 1.5B chỉ xuất hiện trong Table 1 dưới dạng trung bình nhóm "Math Easy" (GSM8K, AMC23, MATH500): 65,7 → 69,4, độ dài 9.738 → 8.934 token. Tỷ lệ kích hoạt trên GSM8K chỉ 2,0% với 4 mô hình lớn hơn (Fig. 5).

| Tiêu chí | RPDI-EE gốc | DEER | SEAL | Overclocking | NoThinking | Đồ án |
|---|---|---|---|---|---|---|
| Không cần huấn luyện, một chuỗi suy luận | Có | Có, thêm đáp án thử | Có, thêm vector tính trước | Không (cần probe) | Có | Có (PP1) |
| Mô hình suy luận ≤ 2B | Có | Có | Có | Không | Không | Có |
| Ngân sách ≤ 1.024 token | Không | Không | Không | Có | Có (≈ 700) | Có |
| Đối chứng cắt cứng hoặc ngẫu nhiên | Không | Không | Một điểm | Prompt, nhiệt độ | Budget forcing | Có |
| Khoảng tin cậy, kiểm định cặp | Không | Không | Không | Không | Không | Có |

**Cẩn trọng khi viết chương này.**

- Các số trong file tổng quan lấy từ bản HTML trên arXiv, phải mở PDF kiểm tra trước khi đưa vào report.
- Bài số 31 đến 39 mới đọc abstract. EntroCut (#31) nhắm đúng mô hình suy luận cỡ nhỏ với cắt theo entropy, nên **cần đọc toàn văn** trước khi viết "chưa ai làm".
- Có hai bài cùng tên LEASH: Quamar và Areeb 2025 (dừng theo entropy, không huấn luyện) và Li 2025 (RL phạt độ dài).
- Tác giả đầu của RPDI-EE là **Guan**, không phải Li như một số file cũ ghi.
- Repo `guanziju/RPDI-EE` có script baseline và tài liệu phản biện, **không** có mã bộ giám sát. Viết "không tìm thấy bản cài đặt bộ giám sát do tác giả công bố", không viết "không có mã nguồn".
