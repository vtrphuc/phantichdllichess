import sys
from pathlib import Path
from exceptions import InvalidChessDataError
from io_utils import (load_opening_book, read_csv_file, write_csv_file,
                      write_json_file, write_text_file)
from ml_model import FEATURE_SETS, format_result, predict_win_probability, save_model, train_and_evaluate
from models import ChessDataset
from predictor import run_interactive
from preprocessing import build_features, clean_data

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "games.csv"
ECO_PATH = BASE_DIR / "data" / "eco_openings.json"
CLEAN_PATH = BASE_DIR / "data" / "games_clean.csv"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "saved_models"

SAMPLE_GAMES = [
    ("elo bằng nhau", 1500, 1500, "C"),
    ("trắng mạnh hơn 300 điểm", 1800, 1500, "B"),
    ("đen mạnh hơn 400 điểm", 1400, 1800, "D"),
]

def check_records(raw):
    dataset = ChessDataset()
    processed = dataset.load_from_dataframe(raw)
    print(f"đã kiểm tra {processed:,} ván: {len(dataset):,} hợp lệ, {len(dataset.errors):,} lỗi")
    if dataset.errors:
        lines = [f"{game_id}: {message}" for game_id, message in dataset.errors]
        write_text_file("\n".join(lines), OUTPUT_DIR / "invalid_records.txt")
    return dataset

def prepare_data(dataset, book):
    df, report = clean_data(dataset.to_dataframe())
    print(f"loại {report['duplicates_removed']:,} ván trùng, "
          f"{report['missing_removed']:,} ván thiếu dữ liệu, "
          f"{report['outliers_removed']:,} ván ngoại lai; "
          f"còn lại {report['rows_end']:,}/{report['rows_start']:,} ván\n")
    df = build_features(df, book)
    write_csv_file(df, CLEAN_PATH)
    return df

def train_models(df):
    results = {key: train_and_evaluate(df, key) for key in FEATURE_SETS}
    text = "\n".join(format_result(result) for result in results.values())
    print(text)

    write_text_file(text, OUTPUT_DIR / "model_report.txt")
    summary = {
        key: {"tieude": r["title"], "somautrain": r["n_train"], "somaukiemtra": r["n_test"], **r["metrics"]}
        for key, r in results.items()
    }
    write_json_file(summary, OUTPUT_DIR / "model_report.json")
    for key, result in results.items():
        save_model(result["pipeline"], MODEL_DIR / f"model_{key.lower()}.joblib")
    return results

def show_sample_predictions(pipeline):
    print("dự đoán mẫu (mô hình a):")
    for label, white, black, group in SAMPLE_GAMES:
        p = predict_win_probability(pipeline, "A", white, black, group)
        print(f"  {label:<25} {white} vs {black}: trắng {p['white']:.1%} - đen {p['black']:.1%}")

def run():
    raw = read_csv_file(CSV_PATH)
    book = load_opening_book(ECO_PATH)
    dataset = check_records(raw)
    df = prepare_data(dataset, book)
    results = train_models(df)
    model_a = results["A"]["pipeline"]
    show_sample_predictions(model_a)
    run_interactive(model_a, book)

def main():
    try:
        run()
    except InvalidChessDataError as error:
        print(f"lỗi: {error}")
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())