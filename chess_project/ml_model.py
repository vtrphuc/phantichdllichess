from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from exceptions import DataFileError, InvalidChessDataError
from models import validate_rating

RANDOM_STATE = 42
TEST_SIZE = 0.2
VALID_GROUPS = ("A", "B", "C", "D", "E")
MOVE_FEATURES = ["anquan", "chieutuong", "nhapthanhgan", "nhapthanhxa", "phongcap"]

FEATURE_SETS = {
    "A": {
        "title": "mô hình a (đặc trưng trước ván)",
        "numeric": ["chenhlechelo", "elotrungbinh"],
        "categorical": ["nhomkhaicuoc"],
    },
    "B": {
        "title": "mô hình b (thêm đặc trưng từ nước đi)",
        "numeric": ["chenhlechelo", "elotrungbinh"] + MOVE_FEATURES,
        "categorical": ["nhomkhaicuoc"],
    },
}

def feature_columns(key):
    spec = FEATURE_SETS[key]
    return spec["numeric"] + spec["categorical"]
def prepare_xy(df, key):
    phanthang = df[df["winner"].isin(["white", "black"])]
    y = (phanthang["winner"] == "white").astype(int)
    return phanthang[feature_columns(key)], y
def build_pipeline(key):
    spec = FEATURE_SETS[key]
    tiendoan = ColumnTransformer([
        ("num", StandardScaler(), spec["numeric"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), spec["categorical"]),
    ])
    return Pipeline([("prep", tiendoan), ("clf", LogisticRegression(max_iter=1000))])
def ten_gon(ten):
    ten = ten.split("__", 1)[1]
    return ten.replace("nhomkhaicuoc_", "khaicuocnhom").lower()
def bang_he_so(pipeline):
    ten = [ten_gon(t) for t in pipeline.named_steps["prep"].get_feature_names_out()]
    heso = pipeline.named_steps["clf"].coef_[0]
    bang = pd.DataFrame({"dactrung": ten, "hesohoiquy": heso})
    thutu = bang["hesohoiquy"].abs().sort_values(ascending=False).index
    return bang.reindex(thutu).reset_index(drop=True)

def bang_nham_lan(ma_tran):
    return pd.DataFrame(ma_tran, index=["thucteden", "thuctetrang"], columns=["doanden", "doantrang"])

def bang_phan_loai(y_test, dudoan):
    bc = classification_report(y_test, dudoan, target_names=["denthang", "trangthang"], output_dict=True)
    hang = []
    for ten, khoa in [("denthang", "denthang"), ("trangthang", "trangthang"),
                      ("trungbinhdon", "macro avg"), ("trungbinhtrongso", "weighted avg")]:
        r = bc[khoa]
        hang.append([ten, f"{r['precision']:.2f}", f"{r['recall']:.2f}",
                     f"{r['f1-score']:.2f}", f"{int(r['support'])}"])
    tong = int(bc["macro avg"]["support"])
    hang.insert(2, ["dochinhxactong", "", "", f"{bc['accuracy']:.2f}", f"{tong}"])
    bang = pd.DataFrame(hang, columns=["hang", "dochinhxac", "dophu", "diemf1", "soluong"]).set_index("hang")
    bang.index.name = None
    return bang

def train_and_evaluate(df, key):
    X, y = prepare_xy(df, key)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    pipeline = build_pipeline(key)
    pipeline.fit(X_train, y_train)

    dudoan = pipeline.predict(X_test)
    xacsuat = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "dochinhxactong": float(accuracy_score(y_test, dudoan)),
        "mocdoanbua": float(max(y_test.mean(), 1 - y_test.mean())),
        "dochinhxac": float(precision_score(y_test, dudoan)),
        "dophu": float(recall_score(y_test, dudoan)),
        "diemf1": float(f1_score(y_test, dudoan)),
        "rocauc": float(roc_auc_score(y_test, xacsuat)),
        "manhamlan": confusion_matrix(y_test, dudoan).tolist(),
    }
    return {
        "key": key,
        "title": FEATURE_SETS[key]["title"],
        "pipeline": pipeline,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "metrics": metrics,
        "manhamlan": bang_nham_lan(metrics["manhamlan"]),
        "baocao": bang_phan_loai(y_test, dudoan),
        "heso": bang_he_so(pipeline),
        "X_test": X_test,
        "y_test": y_test,
    }
def predict_win_probability(pipeline, key, white_elo, black_elo, opening_group=None, move_features=None):
    elotrang = validate_rating(white_elo, "elo trắng")
    eloden = validate_rating(black_elo, "elo đen")

    if opening_group is None:
        cacnhom = VALID_GROUPS
    else:
        nhom = str(opening_group).strip().upper()
        if nhom not in VALID_GROUPS:
            raise InvalidChessDataError(f"nhóm khai cuộc phải là một trong {VALID_GROUPS}", field="nhomkhaicuoc")
        cacnhom = (nhom,)
    dong_goc = {"chenhlechelo": elotrang - eloden, "elotrungbinh": (elotrang + eloden) / 2}
    if key == "B":
        move_features = move_features or {}
        thieu = [ten for ten in MOVE_FEATURES if ten not in move_features]
        if thieu:
            raise InvalidChessDataError(f"mô hình b thiếu đặc trưng: {thieu}", field="move_features")
        dong_goc.update({ten: move_features[ten] for ten in MOVE_FEATURES})
    X = pd.DataFrame([{**dong_goc, "nhomkhaicuoc": nhom} for nhom in cacnhom])[feature_columns(key)]
    p_white = float(pipeline.predict_proba(X)[:, 1].mean())
    return {"white": p_white, "black": 1 - p_white}
def save_model(pipeline, path):
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, path)
    except OSError as error:
        raise DataFileError(f"không lưu được mô hình {path} ({error})") from error
def format_result(result):
    m = result["metrics"]
    dong = [
        f" {result['title']} ",
        f"somautrain / somaukiemtra: {result['n_train']:,} / {result['n_test']:,}",
        f"dochinhxactong: {m['dochinhxactong']:.4f} (mocdoanbua: {m['mocdoanbua']:.4f})",
        f"dochinhxac: {m['dochinhxac']:.4f} | dophu: {m['dophu']:.4f} | diemf1: {m['diemf1']:.4f}",
        f"rocauc: {m['rocauc']:.4f}",
        "",
        "manhamlan:",
        result["manhamlan"].to_string(),
        "",
        "baocaophanloai:",
        result["baocao"].to_string(),
        "",
        "hesohoiquy (sắp theo độ lớn):",
        result["heso"].to_string(index=False, float_format=lambda v: f"{v:+.4f}"),
        "",
    ]
    return "\n".join(dong)