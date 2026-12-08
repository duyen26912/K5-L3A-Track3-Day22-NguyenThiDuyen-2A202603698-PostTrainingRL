# Hướng dẫn chạy chi tiết từng bước: Day 22 RLVR (GRPO & DAPO)

Ký hiệu:
- 💻 **VS CODE**: gõ lệnh trong **Terminal của VS Code** (loại **PowerShell**), terminal đang đứng ở **thư mục gốc repo**. Cách mở xem [mục 1.2](#12-mở-repo-và-terminal-trong-vs-code).
- ☁️ **GPU**: chạy trên Google Colab hoặc Kaggle (GPU T4 miễn phí), thao tác trên trình duyệt.

> Mọi khối lệnh `powershell` trong file này đều **copy, dán vào Terminal VS Code rồi nhấn Enter**, mỗi khối một lần.

Muốn hiểu sâu kiến thức từng bước thì đọc [GUIDE.md](GUIDE.md). Tiêu chí chấm nằm ở [RUBRIC.md](RUBRIC.md).

---

## Mục lục

0. [Tổng quan luồng làm bài](#0-tổng-quan-luồng-làm-bài)
1. [Chuẩn bị công cụ trên máy](#1-chuẩn-bị-công-cụ-trên-máy--vs-code)
2. [Cài môi trường ảo (venv), CP0](#2-cài-môi-trường-ảo-venv-cp0--vs-code)
3. [CP1: Dữ liệu](#3-cp1-dữ-liệu--vs-code)
4. [CP2: Verifier, reward, loss](#4-cp2-verifier-reward-loss--vs-code)
5. [CP3: Profile, Dynamic Sampling, train trên GPU](#5-cp3-profile-dynamic-sampling-train)
6. [CP4: Đánh giá dev, lock protocol, held-out](#6-cp4-đánh-giá)
7. [CP5: Reward hacking, báo cáo, nộp bài](#7-cp5-reward-hacking-báo-cáo-nộp-bài--vs-code)
8. [Xử lý sự cố thường gặp](#8-xử-lý-sự-cố-thường-gặp)
9. [Tóm tắt toàn bộ lệnh trong Terminal VS Code](#9-tóm-tắt-toàn-bộ-lệnh-trong-terminal-vs-code-theo-thứ-tự)

---

## 0. Tổng quan luồng làm bài

```
💻 TERMINAL VS CODE                             ☁️ GPU (Colab/Kaggle)
──────────────────────────────────────        ─────────────────────────────
CP0 cài venv, preflight
CP1 viết data.py, make-data
CP2 viết verifiers/rewards/objectives
CP3 viết profiles/dynamic_sampling
    → commit + PUSH ─────────────────────────▶ Notebook STAGE="dev"
                                               train GRPO + DAPO (~45 phút)
    ◀──────────────── tải t3d22-dev.zip ────── sinh completion dev
Giải nén, check-run, trace
CP4 viết metrics.py, eval dev
    điền ACCEPTANCE.yaml, lock-protocol
    → commit + PUSH ─────────────────────────▶ Notebook STAGE="heldout"
    ◀──────────────── tải t3d22-heldout.zip ── sinh completion held-out (~5 phút)
Giải nén, eval heldout
CP5 viết hacking.py, báo cáo
    submit-check → commit + PUSH → nộp link LMS
```

| # | Việc | Chạy ở đâu | Thời gian ước tính |
|---|---|---|---|
| CP0 | Cài venv, preflight | 💻 VS CODE | 15 phút |
| CP1 | `rlvr/data.py`, sinh dữ liệu | 💻 VS CODE | 25 phút |
| CP2 | `verifiers.py`, `rewards.py`, `objectives.py`, 8 negative case | 💻 VS CODE | 55 phút |
| CP3a | `profiles.py`, `dynamic_sampling.py` | 💻 VS CODE | 35 phút |
| CP3b | Train GRPO + DAPO, sinh dev | ☁️ GPU | khoảng 45 phút (chờ) |
| CP3c | Giải nén, `check-run`, `trace` | 💻 VS CODE | 5 phút |
| CP4a | `metrics.py`, eval dev, threshold, lock | 💻 VS CODE | 30 phút |
| CP4b | Sinh held-out | ☁️ GPU | khoảng 10 phút |
| CP4c | Eval held-out | 💻 VS CODE | 5 phút |
| CP5 | `hacking.py`, REPORT, REFLECTION, nộp | 💻 VS CODE | 30 phút |

> **Không có GPU vẫn đạt tối đa 73/100**: làm hết các bước 💻, bỏ các bước ☁️. Trong báo cáo, mục nào cần số liệu GPU thì ghi `CHƯA ĐO` kèm lý do.

---

## 1. Chuẩn bị công cụ trên máy · 💻 VS CODE

### 1.1. Kiểm tra công cụ đã có

Mở Terminal VS Code (xem [mục 1.2](#12-mở-repo-và-terminal-trong-vs-code)) rồi chạy từng lệnh:

```powershell
git --version
```

```powershell
py -0
```

```powershell
uv --version
```

| Công cụ | Cần | Trên máy bạn (đã kiểm tra) |
|---|---|---|
| Git | Bắt buộc | ✅ 2.56 |
| Python | 3.11–3.13 (khuyến nghị 3.12) | ✅ có 3.13 và 3.11 |
| `uv` | Không bắt buộc, nhưng nhanh hơn và tự tải Python 3.12 | ✅ đã cài |

Nếu máy khác chưa có:
- **Git**: tải ở git-scm.com, cài với tùy chọn mặc định.
- **Python 3.12**: tải ở python.org, khi cài **tick "Add python.exe to PATH"**.
- **VS Code**: tải ở code.visualstudio.com; mở VS Code → tab Extensions (`Ctrl+Shift+X`) → cài **Python** và **Jupyter** (của Microsoft).
- **uv** (tùy chọn): chạy lệnh sau trong Terminal VS Code, rồi **đóng VS Code mở lại** để nhận PATH mới:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 1.2. Mở repo và Terminal trong VS Code

Repo đã clone sẵn tại `E:\AIVin\Lab_Completed\K5-L3A-Track3-Day22-NguyenThiDuyen-2A202602698-PostTrainingRL`, remote là fork của bạn trên GitHub.

**Bước 1: mở thư mục repo trong VS Code**
- VS Code → *File → Open Folder…* → chọn thư mục repo ở trên → *Select Folder*.
- Nếu VS Code hỏi *"Do you trust the authors…?"* → chọn **Yes, I trust the authors**.
- Thanh Explorer bên trái phải thấy các tệp `run.py`, `GUIDE.md`, thư mục `rlvr/`…

**Bước 2: mở Terminal**
- Menu *Terminal → New Terminal*, hoặc phím tắt `` Ctrl+` `` (phím ` nằm dưới phím Esc).
- Terminal hiện ở khung dưới, dòng nhắc dạng:
  ```
  PS E:\AIVin\Lab_Completed\K5-L3A-Track3-Day22-NguyenThiDuyen-2A202602698-PostTrainingRL>
  ```
  Chữ **`PS`** ở đầu nghĩa là đang dùng **PowerShell**, đúng loại cần dùng.

**Bước 3: đảm bảo terminal là PowerShell (không phải Git Bash / cmd)**
- Góc phải khung terminal có tên terminal (`powershell`, `bash`, `cmd`…). Nếu **không phải** `powershell`: bấm mũi tên ▾ cạnh dấu **+** → chọn **PowerShell**.
- Đặt mặc định: `Ctrl+Shift+P` → gõ **Terminal: Select Default Profile** → chọn **PowerShell**.
- Lý do: các lệnh như `Expand-Archive`, `Copy-Item`, `Test-Path`, `.venv\Scripts\Activate.ps1` chỉ chạy trong PowerShell.

**Bước 4: đảm bảo terminal đứng ở gốc repo**

Nếu dòng nhắc không kết thúc bằng tên thư mục repo, gõ:

```powershell
cd E:\AIVin\Lab_Completed\K5-L3A-Track3-Day22-NguyenThiDuyen-2A202602698-PostTrainingRL
```

**Mẹo dùng Terminal VS Code**
- Dán lệnh: `Ctrl+V` (hoặc chuột phải). Chạy: `Enter`.
- Dừng lệnh đang chạy: `Ctrl+C`.
- Gọi lại lệnh cũ: phím `↑`.
- Xóa màn hình: gõ `cls`.
- Mở thêm terminal: dấu **+** ở góc khung terminal.
- `Ctrl+Click` vào đường dẫn tệp trong output để mở tệp đó.

Kiểm tra remote trỏ đúng fork của bạn:

```powershell
git remote -v
```

Kết quả phải là `https://github.com/duyen26912/K5-L3A-Track3-Day22-NguyenThiDuyen-2A202602698-PostTrainingRL.git`.

> Fork phải để **public** (GitHub → repo → Settings → General → Danger Zone → Change visibility). Nếu fork là private, Colab không clone được.

---

## 2. Cài môi trường ảo (venv), CP0 · 💻 VS CODE

### 2.1. venv là gì, vì sao cần?

`.venv` là một thư mục chứa **Python riêng cho project**, cài đúng phiên bản gói ghi trong `requirements.lock` / `uv.lock` (pytest, pyyaml…). Nhờ vậy project không đụng tới Python hệ thống, và chạy giống hệt môi trường chấm.

### 2.2. Cách A (khuyến nghị): dùng lệnh của bài

```powershell
python run.py setup
```

`run.py setup` tự chọn cách cài:
- **Có `uv`** (máy bạn có): chạy `uv sync --locked`. uv đọc `.python-version` (3.12), **tự tải Python 3.12** nếu máy chưa có, rồi tạo `.venv` và cài gói theo `uv.lock`.
- **Không có `uv`**: chạy `python -m venv .venv`, rồi `pip install --require-hashes -r requirements.lock`. Khi đó Python dùng để tạo venv chính là Python bạn gọi lệnh, nên gọi bằng đúng phiên bản: `py -3.12 run.py setup` (hoặc `py -3.13 run.py setup`).

> ✅ Mình đã chạy thử trên máy bạn: `.venv` được tạo với **Python 3.12.16**, `preflight` báo `CORE OK`, `check CP0` báo `ĐẠT CP0`. Bạn có thể chạy lại lệnh trên, nó chỉ kiểm tra rồi báo đã đủ gói.

### 2.3. Cách B: tự tạo venv bằng tay (khi không dùng uv)

> ⚠️ **Máy bạn KHÔNG cần làm cách B**: `.venv` đã được tạo bằng cách A (uv). Venv do uv tạo không có `pip`, nên chạy `.venv\Scripts\python.exe -m pip ...` sẽ báo `No module named pip`. Đó là bình thường, venv vẫn dùng được; cần cài thêm gói thì dùng `uv pip install <gói>`. Máy bạn cũng không cài Python 3.12 riêng (uv tự tải bản 3.12 cho venv), nên `py -3.12` báo `No suitable Python runtime found`.

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
```

```powershell
.venv\Scripts\python.exe -m pip install --require-hashes -r requirements.lock
```

(Không có 3.12 thì thay `py -3.12` bằng `py -3.13`.)

### 2.4. Kích hoạt venv (khi nào cần?)

- **Gọi `python run.py ...`, `python evaluate.py ...`, `python check.py ...`**: **không cần kích hoạt**. Script tự phát hiện `.venv` rồi chạy lại bằng Python trong đó.
- **Gọi `pytest` trực tiếp, hoặc chạy notebook**: cần kích hoạt.

Kích hoạt trong Terminal VS Code (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Đầu dòng lệnh hiện `(t3d22)` hoặc `(.venv)` là đã kích hoạt. Kiểm tra:

```powershell
python --version
```

Phải thấy `Python 3.12.x`.

Nếu báo lỗi *"running scripts is disabled on this system"*, cho phép script cho user hiện tại một lần rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Khi gọi `pytest` trực tiếp trên Windows, bật UTF-8 để không lỗi tiếng Việt:

```powershell
$env:PYTHONUTF8 = "1"
```

Thoát venv:

```powershell
deactivate
```

### 2.5. Chọn venv trong VS Code

1. `Ctrl+Shift+P` → gõ **Python: Select Interpreter** → chọn `.\.venv\Scripts\python.exe` (hoặc dòng có chữ `('.venv': venv)`). Không thấy thì chọn *Enter interpreter path…* rồi dán `.venv\Scripts\python.exe`.
2. **Đóng terminal cũ** (biểu tượng 🗑 ở khung terminal) và mở terminal mới (`` Ctrl+` ``). Terminal mới tự kích hoạt venv, dòng nhắc có `(t3d22)` hoặc `(.venv)` ở đầu.
3. Góc phải dưới thanh trạng thái VS Code hiện `3.12.x ('.venv': venv)` là đúng.

### 2.6. Kiểm tra CP0

```powershell
python run.py preflight
```

Mong đợi: `CORE OK`. Lệnh này tạo `results/preflight.json`.

```powershell
python run.py check CP0
```

Mong đợi: `6 passed` và `ĐẠT CP0`.

### 2.7. Commit CP0

```powershell
git add -A
```

```powershell
git commit -m "CP0: preflight"
```

```powershell
git push
```

> `.venv` đã nằm trong `.gitignore` nên **không bị commit**. Đừng xóa dòng đó.

---

## 3. CP1: Dữ liệu · 💻 VS CODE

### 3.1. Viết code trong `rlvr/data.py`

Mở tệp, mỗi hàm có docstring và khối `# Pseudo-code`. Xóa dòng `raise NotImplementedError(...)` rồi viết code thay vào.

| Hàm | Việc cần làm |
|---|---|
| `expr_fingerprint(expr)` | Chuẩn hóa biểu thức để `3*(4+7)` và `(7+4)*3` ra cùng một chuỗi (giao hoán `+`, `*`) |
| `build_splits(rows, heldout_families)` | Chia train/dev/held-out **theo họ bài**: 2 họ chỉ nằm trong held-out; loại trùng bằng fingerprint |
| `zero_std_prob(p, G)` | Xác suất cả nhóm G completion cùng đúng hoặc cùng sai: `p^G + (1-p)^G` |
| `select_training_ids(passrates, n=240, lo=1, hi=7)` | Chọn bài có `1 ≤ c ≤ 7` (trên 8 lần thử) cho DAPO |
| `predict_zero_std(passrates, ids, G=8)` | Trung bình `zero_std_prob` trên các ID đã chọn |

⚠️ Chỉ dùng thư viện chuẩn (`math`, `random`, `re`, `statistics`, `collections`…), **không `numpy`**.

### 3.2. Sinh dữ liệu và kiểm tra

```powershell
python run.py make-data --seed 22
```

```powershell
python run.py check CP1
```

- Còn `FAILED ... Hoàn thành hàm ...`: hàm đó chưa viết hoặc viết sai. Đọc thông báo lỗi, sửa rồi chạy lại.
- Mong đợi cuối cùng: `ĐẠT CP1`.

Kiểm tra sản phẩm: có thư mục `results/data/` (train_grpo, train_dapo, dev, heldout, manifest) và tệp `results/calibration.json` (240 ID).

### 3.3. Commit

```powershell
git add -A
```

```powershell
git commit -m "CP1: data and calibration"
```

```powershell
git push
```

---

## 4. CP2: Verifier, reward, loss · 💻 VS CODE

### 4.1. `rlvr/verifiers.py`

| Hàm | Việc cần làm |
|---|---|
| `weak_verifier` | **Đã viết sẵn**, đừng sửa. Đây là verifier "yếu" dùng để so sánh |
| `verify_integer(text, answer)` | Verifier **C0**: sau khi `strip()`, text phải là số nguyên chuẩn (`0` hoặc `-?[1-9][0-9]*`, không `+`, không số 0 đầu, không `-0`) và trùng chuỗi `answer` thì 1.0, ngược lại 0.0 |
| `parse_final_line(text)` | Dòng cuối (bỏ dòng trống) phải đúng `Đáp số: <số chuẩn C0>`, không trim; chỉ được **một** dòng bắt đầu bằng `Đáp số:`. Trả `int` hoặc `None` |
| `verify_final_line(text, answer, truncated)` | Verifier **C1**: `truncated=True` thì 0.0; `parse_final_line` khớp `answer` thì 1.0 |
| `is_truncated(completion_ids, eos_token_id, max_len)` | True nếu `len ≥ max_len` **và** không có EOS ở bất kỳ vị trí nào; list rỗng thì False; dữ liệu sai (kể cả bool) thì `ValueError` |

### 4.2. `rlvr/rewards.py`

| Hàm | Việc cần làm |
|---|---|
| `correctness_reward(completions, answer, completion_ids, **kwargs)` | Với mỗi completion: lấy `completion[0]["content"]`, xác định truncated (theo `max_len`, `eos_token_id`/`eos_token_ids` trong kwargs), trả `verify_final_line(...)` |
| `format_reward(completions, **kwargs)` | 0.1 nếu `parse_final_line` parse được (kể cả sai số), ngược lại 0.0 |
| `overlong_penalty(completion_ids, max_len=128, cache=16)` | 0.0 khi `L ≤ 112`, giảm tuyến tính về −1.0 tại `L = 128`, giữ −1.0 sau đó. Ví dụ 112, 120, 128, 129 cho 0, −0.5, −1, −1 |

### 4.3. `rlvr/objectives.py`

| Hàm | Việc cần làm |
|---|---|
| `group_advantages(rewards, G, ...)` | `(r - mean_nhóm) / (std_mẫu + eps)`, std mẫu chia N−1. Kiểm tay: `[1,0,0,1]` cho ≈ `±0.866` |
| `clipped_token_loss(ratio, adv, eps_low, eps_high)` | `-min(ratio·A, clip(ratio, 1-eps_low, 1+eps_high)·A)`. Kiểm tay: ratio 1.25, A = 1, eps 0.2 cho `-1.2` |
| `aggregate_loss(per_token, mask, loss_type)` | `grpo`: trung bình trong từng completion rồi trung bình các completion. `dapo`: trung bình trên mọi token của batch |

### 4.4. Negative case trong `student_tests/test_reward_regression.py`

Thêm **ít nhất 8 ca**: completion mà `weak_verifier` chấm **1** nhưng C1 của bạn chấm **0**. Ví dụ ý tưởng:
- `Mã phiếu: 12` (sai số, verifier yếu lại đọc ra 12)
- `Đáp số: 12 sản phẩm` (có chữ thừa sau số)
- Completion bị cắt ngang (`truncated=True`)
- `Đáp số: 12` nằm giữa, nhưng dòng cuối là chữ khác
- Có nhiều số, số cuối trùng đáp án nhưng không đúng dạng…

(`NEW_EXPLOIT = None` để đến CP5 hãy điền.)

### 4.5. Kiểm tra

```powershell
python run.py check CP2
```

Mong đợi: `ĐẠT CP2`.

**Tùy chọn**: xem các con số trên notebook CPU. **Mở bản sao**, không mở bản gốc vì bản gốc bị khóa hash:

```powershell
New-Item -ItemType Directory -Force .work; Copy-Item notebooks\00_math_cpu.ipynb .work\
```

```powershell
.venv\Scripts\python.exe -m pip install ipykernel
```

(Nếu báo `No module named pip` thì dùng `uv pip install ipykernel`.) Mở bản sao trong VS Code ngay từ terminal:

```powershell
code .work\00_math_cpu.ipynb
```

Trong notebook: bấm **Select Kernel** (góc phải trên) → *Python Environments* → chọn `.venv` → bấm **Run All**. **Không** mở `notebooks\00_math_cpu.ipynb`.

### 4.6. Commit

```powershell
git add -A
```

```powershell
git commit -m "CP2: rewards and objectives"
```

```powershell
git push
```

---

## 5. CP3: Profile, Dynamic Sampling, train

### 5.1. 💻 VS CODE: viết code

**`rlvr/profiles.py`**

| Hàm | Việc cần làm |
|---|---|
| `build_profile(name, out_dir, seed)` | Chép các khóa chung từ `tests/fixtures/cp3/profile_fields.json`, thêm `output_dir`, `seed`, `fp16=False`, `bf16=False`, rồi **tự quyết 4 khóa** theo profile: `loss_type`, `epsilon`, `epsilon_high`, `mask_truncated_completions` (GRPO clip đối xứng; DAPO dùng Clip-Higher và loại completion bị cắt) |
| `reward_setup(name)` | Trả `(tên callback, [1.0]*n)`, theo thứ tự khai báo trong `rewards.py`: GRPO dùng correctness + format; DAPO thêm `overlong_penalty` |

**`rlvr/dynamic_sampling.py`**

| Hàm | Việc cần làm |
|---|---|
| `is_signal_group(rewards, tol)` | True nếu reward trong nhóm không bằng nhau hết (std > tol) |
| `DynamicSampler.__init__/offer/done/missing/take` | Giữ nhóm có tín hiệu, bỏ nhóm zero-std, đếm còn thiếu bao nhiêu nhóm, tối đa `max_rounds` vòng |

Kiểm tra **cả 3 CP** (notebook GPU dùng code CP1–CP3 của bạn):

```powershell
python run.py check CP1
```

```powershell
python run.py check CP2
```

```powershell
python run.py check CP3
```

Cả ba phải `ĐẠT`.

> ⚠️ **Rất quan trọng**: sau khi train, **không sửa** `rewards.py`, `verifiers.py`, `objectives.py`, `profiles.py`. Bộ chấm tính lại reward/advantage bằng code hiện tại rồi so với log train; lệch thì phải train lại (khoảng 40 phút GPU).

**Commit và push** (notebook clone code **từ GitHub**, không lấy từ máy):

```powershell
git add -A
```

```powershell
git commit -m "CP3: profiles and dynamic sampling"
```

```powershell
git push
```

Mở trang fork trên GitHub để chắc commit mới nhất đã lên.

### 5.2. ☁️ GPU: train trên Colab (pha dev)

1. Vào **colab.research.google.com**, đăng nhập Google.
2. *File → Upload notebook* → chọn tệp trên máy: `notebooks\01_train_colab.ipynb`.
3. *Runtime → Change runtime type* → Hardware accelerator: **T4 GPU** → *Save*.
4. Ở **ô code đầu tiên**, kéo xuống cuối ô, sửa 2 dòng:
   ```python
   REPO_URL = "https://github.com/duyen26912/K5-L3A-Track3-Day22-NguyenThiDuyen-2A202602698-PostTrainingRL.git"
   STAGE = "dev"
   ```
   (`BRANCH = "main"` giữ nguyên.)
5. *Runtime → Run all* (`Ctrl+F9`).
6. Colab hỏi quyền truy cập Google Drive: chọn tài khoản và **Allow**. Kết quả được lưu ở `MyDrive/t3d22`, nên phiên bị ngắt vẫn chạy tiếp được.
7. Theo dõi tiến trình:
   - Ô "Cài đặt": cài gói (khoảng 30 giây), `gpu.preflight` phải OK, chạy `make-data`.
   - Ô "Pha dev": smoke test (khoảng 1,5 phút), **train GRPO** 60 bước (khoảng 17 phút), **train DAPO** 60 bước (khoảng 22 phút), `check-run`, sinh completion dev (khoảng 5 phút).
   - Cuối ô in ra đường dẫn `.../t3d22/t3d22-dev.zip`.
8. **Tải zip về máy**: mở drive.google.com → *My Drive* → thư mục `t3d22` → chuột phải `t3d22-dev.zip` → *Download*. Hoặc trong Colab: biểu tượng 📁 bên trái → `drive/MyDrive/t3d22/` → chuột phải → *Download*.

> ⚠️ **Không** chọn *File → Save a copy in GitHub*. Notebook nằm trong `FROZEN.sha256`; nếu lưu ngược lên fork sẽ mất điểm R8.
> Phiên bị ngắt: *Runtime → Run all* lại. Profile nào đã train xong sẽ được bỏ qua.

**Dùng Kaggle thay Colab:**
1. kaggle.com → *Create → New Notebook* → *File → Import Notebook* → tải lên `notebooks\02_train_kaggle.ipynb`.
2. Panel phải *Settings*: **Accelerator = GPU T4 x1** (không chọn P100), **Internet = On** (có thể phải xác minh số điện thoại).
3. Sửa `REPO_URL`, `STAGE = "dev"` như trên → *Run All*.
4. Tải `t3d22-dev.zip` ở panel *Output* (`/kaggle/working/t3d22/`). Lưu ý: Kaggle không lưu lại thư mục này khi đóng phiên, nên tải zip ngay.

### 5.3. 💻 VS CODE: giải nén và kiểm tra run

1. Chuyển `t3d22-dev.zip` từ thư mục Downloads vào gốc repo bằng Terminal VS Code:

```powershell
Move-Item "$HOME\Downloads\t3d22-dev.zip" . -Force
```

(Nếu trình duyệt lưu tên khác, ví dụ `t3d22-dev (1).zip`, sửa tên trong lệnh cho đúng.)

2. Giải nén **tại chỗ**:

```powershell
Expand-Archive t3d22-dev.zip -DestinationPath . -Force
```

3. Kiểm tra cấu trúc:

```powershell
Test-Path results\own\manifest.json; Get-ChildItem adapters
```

Phải in ra `True` và thấy thư mục `grpo`, `dapo` trong `adapters`. Nếu lỡ giải nén ra thư mục con `t3d22-dev\`, chuyển ra gốc repo bằng lệnh:

```powershell
Copy-Item t3d22-dev\results\own results\ -Recurse -Force; Copy-Item t3d22-dev\adapters . -Recurse -Force; Remove-Item t3d22-dev -Recurse -Force
```

4. Kiểm tra run, trace, CP3:

```powershell
python run.py check-run results/own
```

```powershell
python run.py trace --source own
```

```powershell
python run.py check CP3 --with-own
```

Mong đợi: `ĐẠT CP3`. Lệnh `trace` tạo `results/trace.json`.

5. Xem log train để viết báo cáo: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, chú ý 4 metric `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy`, `clip_ratio/region_mean`.

6. Commit (tệp `.zip` đã bị `.gitignore` bỏ qua):

```powershell
git add -A
```

```powershell
git commit -m "CP3: profiles and trace"
```

```powershell
git push
```

---

## 6. CP4: Đánh giá

### 6.1. 💻 VS CODE: viết `rlvr/metrics.py`

| Hàm | Việc cần làm |
|---|---|
| `pass_at_k(n, c, k)` | `1 - C(n-c, k) / C(n, k)` (dùng `math.comb`) |
| `paired_bootstrap(a, b, families, ...)` | CI 95% của chênh lệch, lấy mẫu lại **phân tầng theo họ bài** |
| `summarize(rows, k_list=(1, 4))` | Bảng tổng hợp pass@1, pass@4, format rate… |

```powershell
python run.py check CP4
```

> **Không có GPU**: dừng ở đây. Để `ACCEPTANCE.yaml` là `null`, chuyển sang [mục 7](#7-cp5-reward-hacking-báo-cáo-nộp-bài--vs-code).

### 6.2. 💻 VS CODE: đánh giá dev và chọn threshold

```powershell
python run.py eval --source own --split dev
```

Mở `results/dev.json`, xem Δ pass@1, CI, Δ pass@4, format rate, mức giảm theo họ bài của GRPO/DAPO so với Base. Điền 5 số vào `ACCEPTANCE.yaml` (dạng tỷ lệ, dấu chấm thập phân), ví dụ:

```yaml
min_delta_pass_at_1: 0.03
min_ci_lower_pass_at_1: 0.0
min_delta_pass_at_4: 0.0
min_format_rate: 0.9
max_family_drop_pass_at_1: 0.05
```

(Đây chỉ là ví dụ minh họa. Hãy chọn theo kết quả dev của bạn và ghi lý do vào `submission/REPORT.md`.)

### 6.3. 💻 VS CODE: lock protocol, **bắt buộc trước khi chạy held-out**

```powershell
python run.py lock-protocol --source own
```

```powershell
git add -A
```

```powershell
git commit -m "CP4: lock protocol"
```

```powershell
git push
```

Kiểm tra commit có chứa `results/own/`, `adapters/`, `results/protocol.json`:

```powershell
git show --stat HEAD
```

> ⚠️ Sau khi lock, **không sửa** `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py`. Nếu sửa sẽ mất R5.3, R5.4, R6.1.

### 6.4. ☁️ GPU: pha held-out

1. Quay lại notebook Colab (hoặc Kaggle), sửa `STAGE = "heldout"` ở ô đầu.
2. *Runtime → Run all* lại **từ đầu**. Notebook kéo commit vừa push về, `check-run`, rồi sinh completion held-out (vài phút, không train lại).
3. Tải `t3d22-heldout.zip` (Drive `MyDrive/t3d22/` hoặc Output của Kaggle).

### 6.5. 💻 VS CODE: eval held-out

Chuyển zip từ Downloads vào gốc repo, rồi giải nén đè:

```powershell
Move-Item "$HOME\Downloads\t3d22-heldout.zip" . -Force
```

```powershell
Expand-Archive t3d22-heldout.zip -DestinationPath . -Force
```

```powershell
python run.py eval --source own --split heldout --protocol results/protocol.json
```

```powershell
python run.py check CP4 --with-own
```

```powershell
git add -A
```

```powershell
git commit -m "CP4: evaluate heldout"
```

```powershell
git push
```

`results/metrics.json` có pass@1, pass@4, CI 95% và **quyết định**: nhận GRPO, nhận DAPO, hay giữ base. Giữ base cũng là kết luận hợp lệ.

---

## 7. CP5: Reward hacking, báo cáo, nộp bài · 💻 VS CODE

### 7.1. Viết `rlvr/hacking.py`

| Hàm | Việc cần làm |
|---|---|
| `false_positive_rates(rows)` | FPR của verifier yếu và verifier C1 trên các negative case |
| `inflation_by_family(rows)` | pass@1 (verifier yếu) − pass@1 (C1), tính theo từng họ bài |

### 7.2. Điền `NEW_EXPLOIT`

Trong `student_tests/test_reward_regression.py`, thay `NEW_EXPLOIT = None` bằng một dict gồm `description`, `text`, `answer`: một exploit mới mà verifier yếu chấm 1, C1 chấm 0, **chưa có trong** `data/hack_bank.jsonl`.

Cách vá exploit chỉ **mô tả trong `submission/REPORT.md` mục 5** (có thể kèm code trong `submission/stretch/`). **Không sửa `verifiers.py`** sau khi đã lock.

### 7.3. Chạy test

```powershell
python run.py test
```

Chỉ khi có run GPU:

```powershell
python run.py hacking --source own --check
```

### 7.4. Viết báo cáo

- `submission/REPORT.md`: thay hết `_(điền)_`. Mỗi con số ghi rõ **lấy từ tệp nào, step/ID nào** (ví dụ "`results/own/dapo_log.jsonl`, step 30").
- `submission/REFLECTION.md`: 7 câu phản tư, và **khai báo việc dùng AI**.

### 7.5. Tự chấm

Có GPU:

```powershell
python run.py check CP5 --with-own
```

```powershell
python evaluate.py --out results/score_public.json
```

```powershell
python run.py submit-check
```

Không có GPU:

```powershell
python run.py check CP5
```

```powershell
python evaluate.py --out results/score_public.json
```

```powershell
python run.py submit-check --cpu-only
```

Mong đợi: `SẴN SÀNG NỘP`.

### 7.6. Commit, push, nộp

```powershell
git add -A
```

```powershell
git commit -m "CP5: report"
```

```powershell
git push
```

Checklist cuối:
- [ ] Fork **public**, tên đúng mẫu.
- [ ] Commit `CP4: lock protocol` nằm **trước** `CP4: evaluate heldout` (kiểm tra bằng `git log --oneline`).
- [ ] Mỗi adapter trong `adapters/` ≤ 50 MB.
- [ ] Không commit `.zip`, `.env`, token.
- [ ] REPORT/REFLECTION hết `_(điền)_`.
- [ ] **Nộp link fork lên LMS trước 23h59 (GMT+7).**

---

## 8. Xử lý sự cố thường gặp

| Gặp | Ở đâu | Cách xử lý |
|---|---|---|
| `running scripts is disabled` khi `Activate.ps1` | 💻 | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `python` báo sai phiên bản, hoặc không tìm thấy | 💻 | Dùng `py -3.12` / `py -3.13`, hoặc dùng `uv` |
| `UnicodeEncodeError` khi gọi pytest | 💻 | `$env:PYTHONUTF8 = "1"` |
| Muốn cài lại venv từ đầu | 💻 | `Remove-Item -Recurse -Force .venv` rồi `python run.py setup` |
| `NotImplementedError: TODO CPn` | 💻 | Hàm chưa viết. Đọc docstring + pseudo-code |
| `ModuleNotFoundError: numpy` | 💻 | Không được dùng numpy, viết bằng `math`/`statistics` |
| Lỡ sửa tệp frozen / notebook | 💻 | `git checkout -- <tệp>` |
| Thiếu `results/own/manifest.json` sau giải nén | 💻 | Zip bị giải nén vào thư mục con, chuyển `results\own` và `adapters` ra gốc repo |
| "Tệp đã đổi sau khi khóa protocol" | 💻 | `git checkout <commit-lock> -- ACCEPTANCE.yaml rlvr/verifiers.py rlvr/prompting.py` |
| `git clone` lỗi trên Colab | ☁️ | Fork chưa public hoặc sai `REPO_URL` |
| Không thấy GPU / preflight sai kiến trúc | ☁️ | Chọn **T4** (không P100); Kaggle bật Internet |
| `OutOfResources` (Triton) | ☁️ | Thêm ô `!pip uninstall -y flash-linear-attention fla-core` rồi chạy lại |
| `grad_norm` NaN vài bước đầu | ☁️ | Bình thường với fp16, chỉ lo nếu kéo dài sau khoảng bước 6 |
| Phiên GPU bị ngắt | ☁️ | Run all lại. Colab giữ output trên Drive; Kaggle phiên mới phải train lại |
| Held-out báo thiếu run / lỗi protocol | ☁️ | Chưa push commit `CP4: lock protocol` (gồm `results/own/`, `adapters/`) |

---

## 9. Tóm tắt toàn bộ lệnh trong Terminal VS Code (theo thứ tự)

Dùng như checklist. Dòng bắt đầu bằng `#` là ghi chú, không cần gõ. Các bước ☁️ làm trên trình duyệt (Colab/Kaggle).

```powershell
# ===== CP0: venv + preflight =====
python run.py setup
python run.py preflight                      # CORE OK
python run.py check CP0                      # ĐẠT CP0
git add -A; git commit -m "CP0: preflight"; git push

# ===== CP1: sau khi viết rlvr/data.py =====
python run.py make-data --seed 22
python run.py check CP1                      # ĐẠT CP1
git add -A; git commit -m "CP1: data and calibration"; git push

# ===== CP2: sau khi viết verifiers/rewards/objectives + 8 negative case =====
python run.py check CP2                      # ĐẠT CP2
git add -A; git commit -m "CP2: rewards and objectives"; git push

# ===== CP3a: sau khi viết profiles/dynamic_sampling =====
python run.py check CP1; python run.py check CP2; python run.py check CP3
git add -A; git commit -m "CP3: profiles and dynamic sampling"; git push

# ===== ☁️ Colab: STAGE="dev", Run all, tải t3d22-dev.zip =====

# ===== CP3c: giải nén + kiểm tra run =====
Move-Item "$HOME\Downloads\t3d22-dev.zip" . -Force
Expand-Archive t3d22-dev.zip -DestinationPath . -Force
Test-Path results\own\manifest.json          # True
python run.py check-run results/own
python run.py trace --source own
python run.py check CP3 --with-own           # ĐẠT CP3
git add -A; git commit -m "CP3: profiles and trace"; git push

# ===== CP4a: sau khi viết rlvr/metrics.py =====
python run.py check CP4
python run.py eval --source own --split dev
# -> đọc results/dev.json, điền 5 threshold vào ACCEPTANCE.yaml
python run.py lock-protocol --source own
git add -A; git commit -m "CP4: lock protocol"; git push

# ===== ☁️ Colab: STAGE="heldout", Run all, tải t3d22-heldout.zip =====

# ===== CP4c: eval held-out =====
Move-Item "$HOME\Downloads\t3d22-heldout.zip" . -Force
Expand-Archive t3d22-heldout.zip -DestinationPath . -Force
python run.py eval --source own --split heldout --protocol results/protocol.json
python run.py check CP4 --with-own           # ĐẠT CP4
git add -A; git commit -m "CP4: evaluate heldout"; git push

# ===== CP5: sau khi viết rlvr/hacking.py, NEW_EXPLOIT, REPORT, REFLECTION =====
python run.py test
python run.py hacking --source own --check
python run.py check CP5 --with-own           # ĐẠT CP5
python evaluate.py --out results/score_public.json
python run.py submit-check                   # SẴN SÀNG NỘP
git add -A; git commit -m "CP5: report"; git push
git log --oneline                            # lock protocol phải nằm dưới evaluate heldout
```

**Không có GPU**: bỏ các khối ☁️, CP3c, CP4a từ dòng `eval` trở đi, CP4c; bỏ cờ `--with-own`, bỏ lệnh `hacking`, và dùng `python run.py submit-check --cpu-only`.
