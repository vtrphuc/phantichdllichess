import json
from pathlib import Path
import pandas as pd
from exceptions import DataFileError, InvalidChessDataError
from models import OpeningBook, OpeningCategory

def read_csv_file(path):
    file = None
    try:
        file = open(path, "r", encoding="utf-8")
        df = pd.read_csv(file)
    except FileNotFoundError as error:
        raise DataFileError(f"không tìm thấy tệp {path}") from error
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DataFileError(f"tệp csv bị lỗi: {path} ({error})") from error
    else:
        return df
    finally:
        if file:
            file.close()

def read_json_file(path):
    file = None
    try:
        file = open(path, "r", encoding="utf-8")
        data = json.load(file)
    except FileNotFoundError as error:
        raise DataFileError(f"không tìm thấy tệp {path}") from error
    except json.JSONDecodeError as error:
        raise DataFileError(f"tệp json sai cú pháp: {path} ({error})") from error
    else:
        return data
    finally:
        if file:
            file.close()

def load_opening_book(path):
    data = read_json_file(path)
    try:
        categories = [OpeningCategory.from_dict(item) for item in data["ranges"]]
        groups = data.get("groups", {})
    except (KeyError, TypeError) as error:
        raise InvalidChessDataError(f"cấu trúc file eco không đúng: {error}") from error
    return OpeningBook(categories, groups)

def write_text_file(text, path):
    path = Path(path)
    file = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        file = open(path, "w", encoding="utf-8", newline="")
        file.write(text)
    except OSError as error:
        raise DataFileError(f"không ghi được tệp {path} ({error})") from error
    finally:
        if file:
            file.close()

def write_json_file(data, path):
    write_text_file(json.dumps(data, ensure_ascii=False, indent=2), path)

def write_csv_file(df, path):
    write_text_file(df.to_csv(index=False), path)