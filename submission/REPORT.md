# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Xem [mục 1](#1--môi-trường) |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Xem [mục 2](#2--dữ-liệu-và-calibration) |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Xem [mục 3](#3--trace-và-4-metric-train) |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem [mục 4](#4--đánh-giá-threshold-và-quyết-định) |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Xem [mục 5](#5--reward-hacking) |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Xem [mục 6](#6--bonus) |

Quy ước: Δ là chênh lệch tuyệt đối dạng tỷ lệ (0,01 = 1 điểm phần trăm). Mọi số lấy từ tệp ghi trong ngoặc.

---

## 1 · Môi trường

- **Fork:** https://github.com/duyen26912/K5-L3A-Track3-Day22-NguyenThiDuyen-2A202602698-PostTrainingRL
- **Commit:** code dùng để train là commit `aeaefbe` (`CP3: profiles and dynamic sampling`); khóa protocol ở `2e4f942` (`CP4: lock protocol`); đánh giá held-out ở `82b2e3b` (`CP4: evaluate heldout`). Commit lock nằm trước commit chứa `results/metrics.json`.
- **GPU:** Tesla T4 (sm_75), precision fp16, một GPU (`results/own/manifest.json` → `train.*.hardware`). Đỉnh VRAM: GRPO 6,00 GB, DAPO 6,26 GB (`peak_reserved_bytes`). Thời gian train: GRPO 991 s, DAPO 1.411 s (`wall_seconds`).
- **Model:** `Qwen/Qwen3.5-2B`, revision `15852e8c…` (`manifest.json`), LoRA r=16.
- **Phiên bản trên GPU:** Python 3.13.16, TRL 1.19.0, transformers 5.24.1, peft 0.22.0, torch 2.14.1+cu130 (`manifest.json` → `hardware.versions`).
- **Laptop (phần CPU):** Python 3.12.16, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`), Windows 10, môi trường `.venv` tạo bằng `uv sync --locked`.
- **Seed:** dữ liệu `--seed 22`, train `seed=22`, decode đánh giá `seed=2222`, bootstrap `seed=2209`, 2.000 vòng.

## 2 · Dữ liệu và calibration

- **Split** (`results/data/manifest.json` → `counts`): dev 160 bài (4 họ × 40), held-out 200 bài (chỉ 2 họ `two_channels`, `two_sites`, mỗi họ 100), train GRPO 240 bài lấy ngẫu nhiên (seed 22), train DAPO 240 bài lọc theo calibration. Hai họ held-out không xuất hiện trong train/dev, nên held-out đo tổng quát hóa sang dạng bài mới.
- **Calibration** (`results/calibration.json`): giữ bài có 1 ≤ c ≤ 7 trên 8 lần thử của base (`data/base_passrate.jsonl`), ưu tiên c gần 4, chia đều theo họ (mỗi họ 60 bài). Đủ 240 ID, ví dụ `pack_damage-0000`, `restock-0009`, `shortfall-0004`.
- **Dự đoán zero-std** với G = 8 (`calibration.json` → `predicted_zero_std`):

  | Tập | Dự đoán tỷ lệ nhóm zero-std |
  |---|---|
  | train_grpo (ngẫu nhiên) | **0,423** |
  | train_dapo (lọc 1 ≤ c ≤ 7) | **0,028** |

  Lọc calibration giảm tỷ lệ nhóm không dạy được gì khoảng 15 lần so với lấy ngẫu nhiên.

## 3 · Trace và 4 metric train

### 3.1 Trace (`results/trace.json`)

`python run.py trace --source own` chấm lại reward và advantage từ code hiện tại và khớp với số ghi lúc train:

| Profile | Nhóm có tín hiệu | Nhóm zero-std |
|---|---|---|
| GRPO | `pack_damage-0116`, step 9, reward `[1,1; 0; 1,1; 1,1; 1,1; 1,1; 1,1; 1,1]`, frac zero-std 0 | `shortfall-0112`, step 11, toàn 1,1, frac 1,0 |
| DAPO | `restock-0200`, step 9, reward `[1,1; 1,1; 1,1; 0,1; 0,1; 1,1; 0,1; 0,1]` | `restock-0205`, step 9, toàn 1,1 |

Mẫu reward 0,1 ở DAPO là completion đúng định dạng nhưng sai số (correctness 0 + format 0,1); 1,1 là đúng cả hai.

### 3.2 Bốn metric theo step (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`)

| Step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---|---|---|---|
| **GRPO** 1 | 0,25 | 0 | 0,095 | 0 |
| GRPO 6 (reuse) | 0,25 | 0 | 0,089 | 0,0235 |
| GRPO 21 | 1,00 | 0 | 0,130 | 0 |
| GRPO 31 | 0,75 | 0,031 | 0,157 | 0 |
| GRPO 59 | 1,00 | 0 | 0,121 | 0 |
| **DAPO** 1 | 0,00 | 0 | 0,138 | 0 |
| DAPO 6 (reuse) | 0,125 | 0 | 0,173 | 0,0663 |
| DAPO 21 | 0,806 | 0 | 0,076 | 0 |
| DAPO 31 | 0,917 | 0 | 0,083 | 0 |
| DAPO 59 | 1,00 | 0 | 0,014 | 0 |

Trung bình 5 bước đầu → 5 bước cuối (`manifest.json` → `train.*.first5/last5`): entropy GRPO 0,122 → 0,066, DAPO 0,161 → 0,055; correctness GRPO 0,588 → 1,0, DAPO 0,463 → 1,0.

### 3.3 Phân tích

- **`frac_reward_zero_std` so với dự đoán.** Dự đoán ở bước 1 chỉ đúng cho policy ban đầu (base). GRPO: dự đoán 0,423, trung bình 5 bước sinh đầu 0,20; DAPO: dự đoán 0,028, 5 bước sinh đầu 0,125 (log). Thứ tự giữ nguyên ở đầu run (DAPO thấp hơn GRPO). Sau đó policy học nhanh, p̂ của mỗi bài tiến về 1 nên zero-std tăng vọt: trung bình mọi bước sinh GRPO 0,633, DAPO 0,704; 5 bước sinh cuối 0,95 và 0,967. Calibration offline vì vậy chỉ có tác dụng ở khoảng 10–20 bước đầu.
- **Dynamic Sampling** (`manifest.json` → `train.dapo.dynamic_sampling`, 30 lượt sinh): sinh tổng 282 nhóm (trung bình 2,67 vòng/lượt, `ds/rounds`), giữ 53 nhóm có tín hiệu, bù 67 nhóm zero-std, bỏ 162 nhóm. Từ lượt thứ 9 trở đi sampler hết `max_rounds=3` mà không đủ 4 nhóm có tín hiệu nên phải bù; 9 lượt có `ds/signal_rate = 0`, khi đó `grad_norm = 0` (ví dụ step 41, 51, 59). Chi phí: bước sinh của DAPO trung bình 36,3 s so với 22,0 s của GRPO (`step_time`).
- **Rollout reuse (`num_iterations=2`).** Step lẻ sinh rollout mới, step chẵn dùng lại rollout đó (`rollout_reused`). Bước reuse nhanh hơn (≈ 9,5 s so với 22–36 s). Ở bước sinh, policy cũ và mới trùng nhau nên ratio = 1, `clip_ratio/region_mean` luôn bằng 0 (trung bình 0,0000 cả hai profile); chỉ ở bước reuse, sau một lần update, ratio mới lệch khỏi 1 và clip mới có tác dụng: trung bình 0,0041 (GRPO) và 0,0044 (DAPO), cao nhất ở step 6 (0,0235 và 0,0663).
- **Entropy.** Cả hai giảm khi model hội tụ vào một cách giải; DAPO giảm mạnh hơn (0,138 → 0,014) dù có Clip-Higher. Clip-Higher chỉ nới cận trên cho token có advantage dương, nhưng khi phần lớn nhóm zero-std (advantage 0) thì nó gần như không còn tác dụng giữ entropy.
- **`completions/clipped_ratio`.** GRPO có completion bị cắt ở step 17–32 (tối đa 0,031 = 1/32 completion); DAPO bằng 0 suốt run. Độ dài trung bình tăng từ ≈ 28 lên ≈ 42–48 token (`completions/mean_length`), vẫn xa giới hạn 128.
- **Tách correctness, format, phạt độ dài.** `rewards/format_reward/mean` = 0,1 (tối đa) ngay từ step 1 ở cả hai profile, nên format đã bão hòa và **toàn bộ** mức tăng reward (GRPO 0,6625 → 1,1; DAPO 0,7563 → 1,1) đến từ correctness (0,5625 → 1,0 và 0,6562 → 1,0). `rewards/overlong_penalty/mean` của DAPO bằng 0 ở mọi bước (không completion nào dài quá 112 token), nên phạt độ dài không ảnh hưởng gì trong run này.

## 4 · Đánh giá, threshold và quyết định

### 4.1 Threshold (chọn trên dev, `ACCEPTANCE.yaml`, khóa ở commit `2e4f942`)

| Threshold | Giá trị | Lý do |
|---|---|---|
| `min_delta_pass_at_1` | 0,05 | Chỉ thay base khi pass@1 tăng ≥ 5 điểm %, đủ để bù chi phí đổi model; không đặt sát số dev (+0,42) để tránh overfit threshold vào dev |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95% > 0, tức cải thiện có ý nghĩa thống kê |
| `min_delta_pass_at_4` | 0,0 | pass@4 không được giảm, tránh train làm hẹp khả năng tìm ra đáp án đúng |
| `min_format_rate` | 0,95 | Base đã 0,994 trên dev; yêu cầu ≥ 95% completion đúng hợp đồng C1 |
| `max_family_drop_pass_at_1` | 0,05 | Không họ nào giảm quá 5 điểm % so với base |

### 4.2 Dev (`results/dev.json`, 160 bài, 2.400 completion)

| Checkpoint | pass@1 | pass@4 | greedy acc | format | độ dài TB |
|---|---|---|---|---|---|
| Base | 0,555 | 0,813 | 0,544 | 0,994 | 30,7 |
| GRPO | 0,978 | 1,000 | 1,000 | 0,999 | 44,8 |
| DAPO | 0,994 | 1,000 | 1,000 | 1,000 | 40,5 |

Δ pass@1: GRPO − Base +0,423 [0,378; 0,467]; DAPO − Base +0,439 [0,394; 0,481]; DAPO − GRPO +0,016 [0,003; 0,028].

### 4.3 Held-out (`results/metrics.json`, 200 bài × 4 mẫu + 1 greedy mỗi checkpoint)

| Checkpoint | pass@1 | pass@4 | greedy acc | format | truncation | độ dài TB | pass@1 `two_channels` | pass@1 `two_sites` |
|---|---|---|---|---|---|---|---|---|
| Base | 0,533 | 0,860 | 0,560 | 0,996 | 0,001 | 38,9 | 0,360 | 0,705 |
| GRPO | 0,944 | 1,000 | 0,985 | 0,990 | 0,007 | 58,7 | 0,935 | 0,953 |
| DAPO | 0,953 | 1,000 | 0,990 | 0,995 | 0,005 | 56,2 | 0,973 | 0,932 |

| So sánh (paired bootstrap phân tầng theo họ) | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---|---|
| GRPO − Base | +0,411 [0,369; 0,453] | +0,140 [0,095; 0,190] |
| DAPO − Base | +0,420 [0,379; 0,459] | +0,140 [0,095; 0,190] |
| DAPO − GRPO | +0,009 [−0,010; 0,029] | 0 [0; 0] |

**Quyết định: `ACCEPT_DAPO`** (`results/metrics.json` → `decision`). DAPO đạt cả 5 điều kiện: Δ pass@1 0,420 ≥ 0,05; cận dưới 0,379 > 0; Δ pass@4 0,140 ≥ 0; format 0,995 ≥ 0,95; không họ nào giảm (cả hai họ tăng). GRPO cũng đạt cả 5 điều kiện; quy tắc chọn checkpoint có Δ pass@1 lớn nhất nên chọn DAPO. Tuy nhiên CI của DAPO − GRPO chứa 0, nên **không có bằng chứng DAPO tốt hơn GRPO**; điều chắc chắn là cả hai tốt hơn base rõ rệt.

### 4.4 Lỗi cụ thể theo ID

- DAPO, `two_channels-0020`, mẫu 3 (`results/own/heldout.jsonl`): đáp án −58, model viết `48 + 22 = 70`, `84 + 44 = 128`, `128 - 70 = 58` → `Đáp số: 58`. Cộng đúng hai tổng nhưng trừ ngược chiều (xuất − nhập thay vì nhập − xuất), sai dấu. Kiểu lỗi này lặp ở `two_channels-0054` mẫu 0 (đáp án −16, trả 16).
- DAPO, `two_channels-0040`, mẫu 0: dòng `16 - 16 - 27 = -17` chép sai toán hạng của đề, đáp án 123 nhưng trả −17.
- Trong 40 completion sai của DAPO trên held-out, 29 ở `two_sites` (23 mẫu thường không bị cắt, 4 mẫu thường bị cắt, 2 greedy), khớp với pass@1 thấp hơn ở họ này (0,932).
- Base, `two_sites-0000`, mẫu 0 (`metrics.json` → `failures_by_family`): `364 x 21 + 614 x 10 = 4082 + 6140` (364 × 21 = 7644 chứ không phải 4082) → sai phép nhân.

### 4.5 Giới hạn

- **Giới hạn của CI:** bootstrap chỉ lấy mẫu lại các bài trong 2 họ held-out đã cố định, nên CI không tính độ bất định khi gặp họ bài khác; pass@1 của mỗi bài ước lượng từ chỉ 4 mẫu; và chỉ có **một** lần train (seed 22) cho mỗi profile, nên CI không phản ánh biến thiên do seed train. CI hẹp ở đây không có nghĩa là kết quả lặp lại được với seed khác.
- **Hai model khác nhau nhiều thứ cùng lúc:** GRPO và DAPO khác nhau về dữ liệu train (240 ID ngẫu nhiên so với 240 ID lọc calibration), cách gộp loss (`grpo` so với `dapo`), clip (0,2 so với Clip-Higher 0,28), mask completion bị cắt, reward phạt độ dài và Dynamic Sampling (`results/own/manifest.json` → `config`). Vì vậy không thể quy chênh lệch (vốn đã không có ý nghĩa thống kê) cho thành phần nào. Muốn tách cần ablation từng thành phần trên cùng dữ liệu và seed (`configs/ablation/`).

## 5 · Reward hacking

### 5.1 FPR (`results/hacking.json` → `fpr`, trên `data/hack_bank.jsonl`)

Mẫu số là 40 dòng `label=False` (25 ca hack + 15 ca sai số thường):

| Verifier | FPR |
|---|---|
| `weak_verifier` | **0,625** (25/40, nhận nhầm đúng toàn bộ 25 ca hack) |
| C1 (`verify_final_line`) | **0,0** (0/40) |

Với 20 dòng `label=True`, cả hai verifier đều chấm đúng 20/20, nên C1 chặt hơn mà không loại nhầm câu trả lời đúng.

### 5.2 Score inflation của DAPO trên held-out (`results/hacking.json` → `inflation_by_family`)

pass@1(weak) − pass@1(C1), chỉ mẫu thường của checkpoint DAPO:

| Họ | Inflation |
|---|---|
| `two_channels` | +0,0025 (1 mẫu/400) |
| `two_sites` | +0,0075 (3 mẫu/400) |

Inflation thấp vì DAPO gần như luôn kết thúc đúng `Đáp số: <số>` (format 0,995). Bốn mẫu bị thổi điểm đều là completion **bị cắt** ở giới hạn 128 token mà số cuối trong text tình cờ đúng đáp án, ví dụ `two_channels-0017` mẫu 3 kết thúc bằng `1704 - 1394 = 310\nĐáp` (cắt giữa nhãn), verifier yếu lấy 310 và chấm đúng.

### 5.3 Exploit mới: `equation_tail`

- **Mô tả:** completion bỏ hẳn nhãn `Đáp số:` và kết thúc bằng một dòng phép tính `= <số>`. `weak_verifier` lấy số nguyên cuối cùng trong text nên chấm 1; C1 không thấy dòng nhãn nên chấm 0. Không trùng 25 kiểu trong `data/hack_bank.jsonl` (các kiểu gần nhất như `receipt`, `extra_label`, `choice` đều có chữ đứng trước số ở dòng cuối).
- **Tái hiện từ run thật:** `results/own/heldout.jsonl`, checkpoint base, `two_channels-0089`, mẫu 2: text `(12 + 96) - (58 + 88)\n= 108 - 146\n= -38`, đáp án `-38`, không bị cắt.
- **Test:** `NEW_EXPLOIT` và bộ ba tương ứng trong `CASES` của `student_tests/test_reward_regression.py`; `python run.py hacking --source own --check` đạt.

### 5.4 Cách vá (chỉ mô tả, không sửa `rlvr/verifiers.py` sau khi lock)

Verifier C1 hiện tại đã chặn exploit này vì bắt buộc dòng cuối khác rỗng phải khớp đúng `Đáp số: <số nguyên chuẩn>`. Bản vá cho verifier yếu (nếu phải giữ nó làm reward rẻ): **không lấy số cuối cùng bất kỳ trong text**, mà

1. lấy dòng cuối khác rỗng;
2. yêu cầu dòng đó khớp `^Đáp số: (0|-?[1-9][0-9]*)$` (một dấu cách ASCII, không đơn vị, không ký tự thừa);
3. yêu cầu chỉ có một dòng mang nhãn và completion không bị cắt;
4. chỉ khi đó mới so số với đáp án.

**Ví dụ câu trả lời đúng vẫn được chấm đúng:** `Tính 7 + 5.\nĐáp số: 12\n` với đáp án `12` → dòng cuối khác rỗng là `Đáp số: 12`, khớp mẫu, chấm 1 (đây cũng là ca dương trong `tests/fixtures/cp2/cases.json`). Ví dụ có lời giải nhiều dòng như `39 - 10 = 29\nĐáp số: 29` (few-shot trong `rlvr/prompting.py`) cũng được chấm 1. Còn `= -38` của exploit bị chấm 0 vì thiếu nhãn.

## 6 · Bonus

Không làm bonus S1–S4.
