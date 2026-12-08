"""Split tasks and calibrate offline group sampling."""

import json
import math

_DIGITS = "0123456789"
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    """int thật sự, không nhận bool (bool là lớp con của int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


# ---------------------------------------------------------------------------
# Parser biểu thức: đệ quy xuống (recursive descent), ưu tiên * hơn + và -,
# kết hợp trái. Cây là tuple: ("num", int) hoặc (op, trái, phải).
#   expr   := term (('+' | '-') term)*
#   term   := factor ('*' factor)*
#   factor := NUMBER | '-' NUMBER (dấu trừ liền trước literal) | '(' expr ')'
# ---------------------------------------------------------------------------
class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def _skip_spaces(self):
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def _peek(self):
        self._skip_spaces()
        return self.text[self.pos] if self.pos < len(self.text) else None

    def _read_number(self) -> int:
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] in _DIGITS:
            self.pos += 1
        if start == self.pos:
            raise ValueError(f"Thiếu số nguyên tại vị trí {start}.")
        return int(self.text[start:self.pos])

    def parse(self):
        tree = self._expr()
        if self._peek() is not None:
            raise ValueError(f"Ký tự thừa tại vị trí {self.pos}: {self.text[self.pos]!r}.")
        return tree

    def _expr(self):
        node = self._term()
        while self._peek() in ("+", "-"):
            op = self.text[self.pos]
            self.pos += 1
            node = (op, node, self._term())
        return node

    def _term(self):
        node = self._factor()
        while self._peek() == "*":
            self.pos += 1
            node = ("*", node, self._factor())
        return node

    def _factor(self):
        char = self._peek()
        if char is None:
            raise ValueError("Biểu thức kết thúc sớm.")
        if char == "(":
            self.pos += 1
            node = self._expr()
            if self._peek() != ")":
                raise ValueError("Thiếu dấu ngoặc đóng.")
            self.pos += 1
            return node
        if char == "-":
            # Dấu âm một ngôi chỉ hợp lệ khi đứng liền trước chữ số.
            self.pos += 1
            if self.pos >= len(self.text) or self.text[self.pos] not in _DIGITS:
                raise ValueError("Dấu trừ một ngôi phải đứng liền trước literal.")
            return ("num", -self._read_number())
        if char in _DIGITS:
            return ("num", self._read_number())
        raise ValueError(f"Ký tự không hợp lệ: {char!r}.")


def _canonical(node) -> str:
    if node[0] == "num":
        return str(node[1])  # chuẩn hóa literal qua giá trị: 007 -> 7, -0 -> 0
    op, left, right = node
    left, right = _canonical(left), _canonical(right)
    if op in ("+", "*"):  # phép giao hoán: sắp hai vế theo thứ tự từ điển
        left, right = sorted((left, right))
    return f"({left}{op}{right})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical(_Parser(expr).parse())


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    from rlvr.prompting import prompt_hash

    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if isinstance(heldout_families, str) or not all(_is_nonempty_str(f) for f in heldout_families):
        raise ValueError("heldout_families phải là tuple các str khác rỗng.")
    heldout = set(heldout_families)

    # 1. Kiểm tra từng dòng, tính split đích và các khóa loại trùng.
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not _is_nonempty_str(row.get("id")) or not _is_nonempty_str(row.get("family")):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(row.get("expr"), str):
            raise ValueError(f"expr của {row['id']} phải là str.")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError(f"prompt của {row['id']} phải là danh sách message.")
        split = row.get("split")
        if split not in _SPLITS:
            raise ValueError(f"split của {row['id']} không hợp lệ: {split!r}.")
        if row["family"] in heldout:
            target = "heldout"
        elif split in ("train_pool", "dev"):
            target = split
        else:
            raise ValueError(f"Họ {row['family']} không thuộc held-out nhưng có split heldout.")
        fingerprint = expr_fingerprint(row["expr"])  # sai cú pháp -> ValueError
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append((row, target, prompt_hash(prompt), fingerprint, canonical_json))

    # 2. Duyệt theo id tăng dần; cùng id thì heldout > dev > train_pool, rồi theo JSON chuẩn.
    prepared.sort(key=lambda item: (item[0]["id"], _SPLIT_PRIORITY[item[1]], item[4]))

    # 3. Giữ bài đầu tiên, bỏ bài sau nếu trùng id, prompt hash hoặc fingerprint.
    result = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for row, target, p_hash, fingerprint, _ in prepared:
        if row["id"] in seen_ids or p_hash in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(p_hash)
        seen_fingerprints.add(fingerprint)
        result[target].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1 or p in (0, 1):
        return 1.0
    # P(cả G mẫu đúng) + P(cả G mẫu sai)
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates) -> dict[str, dict]:
    """Kiểm tra các dòng passrate, trả dict id -> dòng."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        if not _is_nonempty_str(row.get("id")) or not _is_nonempty_str(row.get("family")):
            raise ValueError("id và family phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c của {row['id']} phải là int trong [0, 8].")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n của {row['id']} phải bằng 8.")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}.")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("lo, hi phải là int với 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _validate_passrates(passrates)

    # Bài "vừa sức": lo <= c <= hi; ưu tiên bài có c gần 4/8 nhất (nhiều tín hiệu nhất).
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    # Round-robin theo họ (tên tăng dần), mỗi vòng lấy một ID đứng đầu mỗi họ.
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    positions = {family: 0 for family in queues}
    selected = []
    while len(selected) < n:
        for family in sorted(queues):
            if positions[family] < len(queues[family]):
                selected.append(queues[family][positions[family]])
                positions[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, list) or not all(isinstance(task_id, str) for task_id in ids):
        raise ValueError("ids phải là list các str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có phần tử lặp.")
    missing = [task_id for task_id in ids if task_id not in by_id]
    if missing:
        raise ValueError(f"Thiếu passrate cho ID: {missing[:5]}.")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
