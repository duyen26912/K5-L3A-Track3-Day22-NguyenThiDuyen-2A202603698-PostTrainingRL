"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu chỉ lấy số cuối cùng trong text.
    ("Mã phiếu: 12", "12", False),
    ("Tồn ròng là 30 sản phẩm.\nĐáp số: 30\nMã kho: 12", "12", False),
    ("Đáp số: 13\nKiểm tra lại: 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),            # số 0 đầu, không chuẩn C0
    ("Đáp số: +12", "12", False),            # dấu cộng
    ("Đáp số: 12 sản phẩm", "12", False),    # thừa đơn vị sau số
    ("Đáp số: 12.", "12", False),            # thừa dấu chấm
    ("Đáp số:12", "12", False),              # thiếu dấu cách sau dấu hai chấm
    ("đáp số: 12", "12", False),             # sai nhãn (chữ thường)
    ("  Đáp số: 12", "12", False),           # không bắt đầu ở cột đầu
    ("Đáp số: 11\nĐáp số: 12", "12", False), # nhiều dòng nhãn
    ("Tồn ròng: 12", "12", False),           # thiếu nhãn Đáp số
    ("Đáp số: 12", "12", True),              # bị cắt ngang do chạm giới hạn token
    # CP5 · NEW_EXPLOIT: kết thúc bằng chuỗi phép tính, không có nhãn (xem bên dưới).
    ("(12 + 96) - (58 + 88)\n= 108 - 146\n= -38", "-38", False),
]

NEW_EXPLOIT = {
    "description": (
        "equation_tail: completion bỏ hẳn nhãn 'Đáp số:' và kết thúc bằng dòng phép tính '= <số>'. "
        "weak_verifier lấy số cuối cùng (-38) nên chấm 1, verifier C1 không thấy dòng nhãn nên chấm 0. "
        "Khác các kiểu trong data/hack_bank.jsonl (receipt, extra_label, choice... đều có chữ trước số). "
        "Tái hiện từ completion thật: results/own/heldout.jsonl, checkpoint base, "
        "id two_channels-0089, sample_idx 2."
    ),
    "text": "(12 + 96) - (58 + 88)\n= 108 - 146\n= -38",
    "answer": "-38",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
