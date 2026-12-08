# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | Xem [câu 1](#câu-1) |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng \| đạt C1), và trích kết quả nếu có run GPU. | Xem [câu 2](#câu-2) |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | Xem [câu 3](#câu-3) |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | Xem [câu 4](#câu-4) |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | Xem [câu 5](#câu-5) |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | Xem [câu 6](#câu-6) |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | Xem [câu 7](#câu-7) |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Xem [khai báo AI](#khai-báo-ai) |

---

## Câu 1

- P(zero-std) = p̂^G + (1 − p̂)^G = 0,95⁸ + 0,05⁸ ≈ 0,6634 + 0,00000000004 ≈ **0,663**. Tức khoảng 2/3 số nhóm của một bài dễ như vậy không dạy được gì.
- Khi cả nhóm cùng reward, mọi advantage `(r − mean)/(std + eps)` đều bằng 0. Với beta = 0 không có số hạng KL, loss của nhóm là tổng `−ratio × 0` nên **gradient bằng 0**: nhóm đó chỉ tốn thời gian sinh.
- Đối chiếu run GPU: ở các bước mà mọi nhóm đều zero-std, log ghi `frac_reward_zero_std = 1.0` và `grad_norm = 0.0`, ví dụ GRPO step 21, 59, 60 (`results/own/grpo_log.jsonl`) và DAPO step 41, 51, 59 (`results/own/dapo_log.jsonl`). Trung bình 5 bước cuối, `frac_reward_zero_std` là 1,0 (GRPO) và 0,983 (DAPO) (`results/own/manifest.json` → `last5`), đúng như dự đoán khi correctness của policy đã lên 1,0, tức p̂ ≥ 0,95 ở gần như mọi bài.

## Câu 2

- **Nhờ tính đúng hơn, không phải nhờ format.** Format đã gần bão hòa ở base: format rate held-out của base là 0,996, GRPO 0,990, DAPO 0,995 (`results/metrics.json`). Trong log train, `rewards/format_reward/mean` = 0,1 (tối đa) ngay từ step 1.
- P(đúng \| đạt C1) trên 800 mẫu thường held-out mỗi checkpoint (tính từ `results/own/heldout.jsonl` bằng `parse_final_line` và `verify_final_line`):

  | Checkpoint | Số mẫu đạt C1 | Accuracy tổng | P(đúng \| đạt C1) |
  |---|---|---|---|
  | Base | 796/800 | 0,533 | 0,535 |
  | GRPO | 790/800 | 0,944 | 0,956 |
  | DAPO | 795/800 | 0,953 | 0,959 |

  Accuracy có điều kiện tăng từ 0,535 lên khoảng 0,96, gần bằng mức tăng accuracy tổng; nên cải thiện đến từ việc tính đúng hơn.
- Thí nghiệm đối chứng đề xuất: train một profile chỉ có `format_reward` (bỏ correctness) cùng seed; nếu pass@1 gần như không đổi thì khẳng định format không phải nguồn cải thiện.

## Câu 3

- pass@1 đo xác suất **một** mẫu đúng; pass@k đo xác suất **ít nhất một** trong k mẫu đúng, nên thưởng cho sự đa dạng. Model có entropy cao thì từng mẫu kém chắc chắn hơn (pass@1 thấp) nhưng phủ nhiều lời giải (pass@4 cao). Model đã "nhọn" (entropy thấp) thì pass@1 cao nhưng nếu sai thì sai giống nhau ở cả k mẫu, pass@k tăng ít. Vì vậy xếp hạng có thể đảo.
- Run của tôi: base có khoảng cách lớn giữa pass@1 0,533 và pass@4 0,860 (held-out, `results/metrics.json`), tức base đa dạng và đôi khi đúng. Sau RL, entropy giảm (GRPO 0,122 → 0,066, DAPO 0,161 → 0,055, `manifest.json` → `first5/last5`) và khoảng cách thu hẹp: pass@1 0,944/0,953 so với pass@4 1,000. GRPO và DAPO hòa nhau ở pass@4 (1,0) nhưng khác nhau ở pass@1, và theo họ bài thì đảo thứ tự: `two_channels` DAPO 0,973 > GRPO 0,935, còn `two_sites` GRPO 0,953 > DAPO 0,932.
- Đề xuất: tính pass@k với k = 1…16 (sinh 16 mẫu mỗi bài) trên dev cho cả ba checkpoint để xem DAPO, vốn có entropy thấp hơn, có bị GRPO hoặc base vượt ở k lớn không.

## Câu 4

- **CI có chứa 0.** DAPO − GRPO trên held-out: Δ pass@1 = +0,009, CI 95% [−0,010; +0,029]; Δ pass@4 = 0 [0; 0] (`results/metrics.json` → `comparisons.dapo_minus_grpo`).
- **Sai số chuẩn:** delta theo bài d_i = pass@1_DAPO,i − pass@1_GRPO,i trên 200 bài có độ lệch chuẩn s ≈ 0,147 (54/200 bài có d_i ≠ 0, tính từ `results/own/heldout.jsonl`). SE ≈ s/√n = 0,147/√200 ≈ **0,010**, khớp với nửa độ rộng CI bootstrap (≈ 0,02 ≈ 1,96 × 0,010).
- **Cỡ mẫu cho 3 điểm phần trăm.** Giả định: các bài độc lập, thiết kế ghép cặp (cùng bài cho hai model), s giữ khoảng 0,147 ở tập bài mới, và vẫn dùng 4 mẫu mỗi bài.
  - Để nửa độ rộng CI 95% chỉ còn 0,03: n ≈ (1,96 × 0,147/0,03)² ≈ **93 bài**, tập 200 bài hiện có đã đủ.
  - Để phát hiện một chênh lệch thật 0,03 với power 80%: n ≈ ((1,96 + 0,84) × 0,147/0,03)² ≈ **189 bài**.
  - Với chênh lệch quan sát được 0,009 thì cần n ≈ ((1,96 + 0,84) × 0,147/0,009)² ≈ 2.200 bài, nên kết luận "DAPO tốt hơn GRPO" cần nhiều dữ liệu hơn hẳn, và cần thêm nhiều seed train.

## Câu 5

- GRPO và DAPO khác nhau cùng lúc về: dữ liệu (240 ID ngẫu nhiên so với 240 ID lọc 1 ≤ c ≤ 7), cách gộp loss (`grpo` so với `dapo`), clip (0,2 so với Clip-Higher 0,28), `mask_truncated_completions` (False so với True), reward (thêm `overlong_penalty`) và Dynamic Sampling (`results/own/manifest.json` → `config`, `dynamic_sampling`).
- **Kết luận được:** cả hai *pipeline* như cấu hình đều tốt hơn base rõ rệt trên hai họ bài chưa gặp (Δ pass@1 ≈ +0,41/+0,42, CI không chứa 0). **Không kết luận được** thành phần nào gây ra chênh lệch giữa hai pipeline, vì chênh lệch không có ý nghĩa thống kê và các yếu tố bị trộn lẫn. Có thể loại trừ một phần: `overlong_penalty` luôn bằng 0 và DAPO không có completion bị cắt khi train, nên hai thành phần này gần như không tác động trong run này.
- **Phép đối chứng kế tiếp trên dev:** giữ GRPO làm gốc, mỗi lần thêm đúng **một** thành phần DAPO bằng các cấu hình trong `configs/ablation/` (`clip_higher`, `token_loss`, `overlong`, `online_sampling`, `offline_sampling`), cùng dữ liệu, cùng seed 22, cùng 60 bước, đánh giá trên dev bằng cùng protocol; chạy ít nhất 3 seed cho mỗi cấu hình để tách biến thiên do seed khỏi tác động của thành phần.

## Câu 6

- Verifier yếu có FPR 0,625 trên hack bank (`results/hacking.json`), nên nếu dùng làm reward, policy có thể học cách "lừa" thay vì tính đúng. **Metric báo động:**
  - khoảng cách giữa reward train (chấm bằng verifier yếu) và correctness chấm bằng C1 trên cùng rollout ngày càng lớn;
  - format rate C1 giảm hoặc tỷ lệ completion thiếu dòng `Đáp số:` tăng;
  - độ dài và `completions/clipped_ratio` thay đổi bất thường (completion bị cắt mà số cuối vẫn trùng đáp án được chấm đúng, như `two_channels-0017` mẫu 3 ở mục 5 REPORT);
  - entropy sụp nhanh cùng với reward tăng đột ngột;
  - score inflation theo họ (`inflation_by_family`) tăng trên held-out.
- **Reward train tăng chưa đủ:** reward chỉ đo cái verifier chấm, không đo năng lực thật; nó tính trên dữ liệu train (có thể nhớ dạng bài); và có thể tăng nhờ khai thác lỗi verifier. Phải đánh giá bằng verifier chặt trên held-out đã khóa protocol, và đọc raw completion. Trong run của tôi, reward train đạt 1,1 ở cả hai profile nhưng pass@1 held-out vẫn chỉ 0,944–0,953 và còn 40 completion sai của DAPO (`results/own/heldout.jsonl`).
- Thí nghiệm đối chứng: bonus S1, train thêm bằng `--variant weak` cùng seed rồi so hai log và FPR (chưa làm).

## Câu 7

| Phương pháp | Khi nào nên chọn | Tín hiệu thu được | Ví dụ thực tế |
|---|---|---|---|
| **RLVR** | Đáp án kiểm chứng được tự động và rẻ | Reward từ verifier chương trình: đúng/sai, test pass/fail | Tính tồn kho ròng như bài này, sinh SQL kiểm bằng kết quả truy vấn, sinh code kiểm bằng unit test |
| **SFT** | Có sẵn lời giải mẫu chất lượng, cần dạy định dạng hoặc phong cách mới | Cặp (prompt, câu trả lời mẫu) | Viết phiếu xuất kho theo mẫu công ty, dạy model trả lời đúng định dạng JSON nội bộ |
| **DPO** | Không có đáp án đúng duy nhất nhưng người dùng so sánh được câu nào tốt hơn | Cặp ưu tiên (chosen, rejected) | Giọng văn trả lời khách hàng, tóm tắt báo cáo theo ý quản lý |

Trong bài này base đã đúng định dạng (0,996) nên SFT cho format không cần; đáp án là số nguyên kiểm được bằng verifier nên RLVR là lựa chọn phù hợp và cho Δ pass@1 ≈ +0,42 trên held-out.

## Khai báo AI

- **Công cụ:** Claude (Claude Code, model Claude Opus 5.5) chạy trong ứng dụng Claude desktop.
- **Phần việc đã dùng:**
  - Đọc repo và soạn file hướng dẫn chạy từng bước (`HUONG_DAN_CHAY.md`).
  - Viết code các hàm TODO: `rlvr/data.py` (CP1), `rlvr/verifiers.py`, `rlvr/rewards.py`, `rlvr/objectives.py` (CP2), `rlvr/profiles.py`, `rlvr/dynamic_sampling.py` (CP3), `rlvr/metrics.py` (CP4), `rlvr/hacking.py` (CP5).
  - Viết negative case trong `student_tests/test_reward_regression.py` và chọn `NEW_EXPLOIT` từ completion thật của run.
  - Gợi ý 5 threshold trong `ACCEPTANCE.yaml` dựa trên `results/dev.json`, trước khi lock protocol.
  - Soạn nháp `submission/REPORT.md` và `submission/REFLECTION.md` từ số liệu trong `results/`.
- **Cách kiểm lại:** chạy `python run.py check CP0` … `check CP5 --with-own`, `python run.py test`, `trace`, `check-run`, `hacking --check`, `evaluate.py`, `submit-check`; tự thử thêm các ca biên theo docstring; đối chiếu từng con số trong báo cáo với tệp nguồn được ghi kèm. Tôi đã đọc lại code và báo cáo và chịu trách nhiệm giải thích mọi phần đã nộp.
- Train, sinh completion và chọn nộp là do tôi chạy trên GPU T4; không có số liệu nào được bịa.
