import sys
from pathlib import Path
import joblib
from exceptions import InvalidChessDataError
from io_utils import load_opening_book
from ml_model import VALID_GROUPS, predict_win_probability
from models import ECO_PATTERN, validate_rating

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "saved_models" / "model_a.joblib"
ECO_PATH = BASE_DIR / "data" / "eco_openings.json"

def read_input(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return "q"
def ask_elo(side):
    while True:
        text = read_input(f"elo quân {side} (q để thoát): ")
        if text.lower() == "q":
            return None
        try:
            return validate_rating(text, f"elo {side}")
        except InvalidChessDataError as error:
            print(f"  nhập lại: {error}")
def ask_opening(book):
    while True:
        text = read_input("khai cuộc - mã eco (vd c41), chữ a-e, hoặc enter để bỏ qua: ").upper()
        if not text:
            return None
        if text in VALID_GROUPS:
            return text
        if ECO_PATTERN.match(text) and book.group_of(text) != "Unknown":
            return book.group_of(text)
        print("  nhập lại: mã eco phải từ a00 đến e99, hoặc một chữ cái từ a đến e")
def show_groups(book):
    print("các nhóm khai cuộc:")
    for group in VALID_GROUPS:
        print(f"  {group.lower()}: {book.group_name(group).lower()}")
def describe_edge(p_white):
    gap = abs(p_white - 0.5)
    side = "trắng" if p_white > 0.5 else "đen"
    if gap < 0.05:
        return "thế trận gần như cân bằng"
    if gap < 0.20:
        return f"{side} nhỉnh hơn"
    return f"{side} có lợi thế lớn"
def show_result(white, black, group, result):
    print()
    print(f"  trắng ({white}): {result['white']:6.1%}")
    print(f"  đen   ({black}): {result['black']:6.1%}")
    print(f"  chênh lệch elo: {white - black:+d}")
    if group:
        print(f"  khai cuộc: nhóm {group.lower()}")
    else:
        print("  khai cuộc: không chọn (lấy trung bình 5 nhóm)")
    print(f"  nhận xét: {describe_edge(result['white'])}")
def run_interactive(pipeline, book):
    print()
    show_groups(book)
    while True:
        print()
        white = ask_elo("trắng")
        if white is None:
            break
        black = ask_elo("đen")
        if black is None:
            break
        group = ask_opening(book)
        result = predict_win_probability(pipeline, "A", white, black, group)
        show_result(white, black, group, result)
def main():
    try:
        pipeline = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("chưa có mô hình đã huấn luyện, hãy chạy main.py trước")
        return 1
    try:
        book = load_opening_book(ECO_PATH)
    except InvalidChessDataError as error:
        print(f"lỗi: {error}")
        return 1
    run_interactive(pipeline, book)
    return 0
if __name__ == "__main__":
    sys.exit(main())