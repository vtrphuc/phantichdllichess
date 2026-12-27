import math
import re
import pandas as pd
from exceptions import InvalidChessDataError

MIN_ELO, MAX_ELO = 100, 3500
MIN_TURNS, MAX_TURNS = 1, 1000
VALID_WINNERS = ("white", "black", "draw")
ECO_PATTERN = re.compile(r"^[A-E]\d{2}$")

MATCH_COLUMNS = ["game_id", "rated", "white_rating", "black_rating", "turns", "winner",
                 "victory_status", "moves", "opening_eco", "opening_name"]

def is_missing(value):
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()

def to_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")

def validate_rating(value, label="rating"):
    try:
        rating = int(value)
    except (ValueError, TypeError) as error:
        raise InvalidChessDataError(f"không phải số hợp lệ: {value!r}", field=label) from error
    if not MIN_ELO <= rating <= MAX_ELO:
        raise InvalidChessDataError(f"elo phải nằm trong khoảng {MIN_ELO}-{MAX_ELO}, nhận {rating}", field=label)
    return rating

class OpeningCategory:
    def __init__(self, code_from, code_to, group, name):
        for code in (code_from, code_to):
            if not ECO_PATTERN.match(code):
                raise InvalidChessDataError(f"mã eco không hợp lệ: {code!r}", field="eco")
        if self.eco_index(code_from) > self.eco_index(code_to):
            raise InvalidChessDataError(f"dải mã bị ngược: {code_from}-{code_to}", field="eco")
        self._code_from = code_from
        self._code_to = code_to
        self._group = group
        self._name = name
    @staticmethod
    def eco_index(code):
        return (ord(code[0]) - ord("A")) * 100 + int(code[1:])
    @property
    def group(self):
        return self._group
    @property
    def name(self):
        return self._name
    def contains(self, eco_code):
        index = self.eco_index(eco_code)
        return self.eco_index(self._code_from) <= index <= self.eco_index(self._code_to)
    @classmethod
    def from_dict(cls, data):
        return cls(data["from"], data["to"], data["group"], data["name"])
    def __repr__(self):
        return f"OpeningCategory({self._code_from}-{self._code_to}, {self._name})"

class OpeningBook:
    def __init__(self, categories, groups=None):
        self._categories = list(categories)
        self._groups = groups or {}
        self._cache = {}
    def find(self, eco_code):
        if eco_code not in self._cache:
            found = None
            if ECO_PATTERN.match(str(eco_code)):
                found = next((c for c in self._categories if c.contains(eco_code)), None)
            self._cache[eco_code] = found
        return self._cache[eco_code]
    def group_of(self, eco_code):
        category = self.find(eco_code)
        return category.group if category else "Unknown"
    def family_of(self, eco_code):
        category = self.find(eco_code)
        return category.name if category else "Unknown"
    def group_name(self, group, lang="name_vi"):
        return self._groups.get(group, {}).get(lang, group)
    def __len__(self):
        return len(self._categories)
class ChessMatch:
    def __init__(self, game_id, white_rating, black_rating, turns, winner,
                 victory_status, moves, opening_eco, opening_name="Unknown", rated=False):
        if is_missing(game_id):
            raise InvalidChessDataError("thiếu mã ván", field="id")
        self.game_id = str(game_id)
        self.white_rating = white_rating
        self.black_rating = black_rating
        self.turns = turns
        self.winner = winner
        self.victory_status = victory_status
        self.moves = moves
        self.opening_eco = opening_eco
        self.opening_name = opening_name
        self.rated = rated
    @property
    def white_rating(self):
        return self._white_rating
    @white_rating.setter
    def white_rating(self, value):
        self._white_rating = validate_rating(value, "white_rating")
    @property
    def black_rating(self):
        return self._black_rating
    @black_rating.setter
    def black_rating(self, value):
        self._black_rating = validate_rating(value, "black_rating")
    @property
    def turns(self):
        return self._turns
    @turns.setter
    def turns(self, value):
        try:
            turns = int(value)
        except (ValueError, TypeError) as error:
            raise InvalidChessDataError(f"không phải số: {value!r}", field="turns") from error
        if not MIN_TURNS <= turns <= MAX_TURNS:
            raise InvalidChessDataError(f"số nước đi phải nằm trong khoảng {MIN_TURNS}-{MAX_TURNS}, nhận {turns}", field="turns")
        self._turns = turns
    @property
    def winner(self):
        return self._winner
    @winner.setter
    def winner(self, value):
        winner = str(value).strip().lower()
        if winner not in VALID_WINNERS:
            raise InvalidChessDataError(f"giá trị không hợp lệ: {value!r}", field="winner")
        self._winner = winner
    @property
    def victory_status(self):
        return self._victory_status
    @victory_status.setter
    def victory_status(self, value):
        if is_missing(value):
            raise InvalidChessDataError("thiếu hình thức kết thúc", field="victory_status")
        self._victory_status = str(value).strip().lower()
    @property
    def moves(self):
        return self._moves
    @moves.setter
    def moves(self, value):
        if is_missing(value):
            raise InvalidChessDataError("thiếu biên bản nước đi", field="moves")
        self._moves = str(value).strip()
    @property
    def opening_eco(self):
        return self._opening_eco
    @opening_eco.setter
    def opening_eco(self, value):
        eco = str(value).strip().upper()
        if not ECO_PATTERN.match(eco):
            raise InvalidChessDataError(f"mã eco sai định dạng: {value!r}", field="opening_eco")
        self._opening_eco = eco
    @property
    def elo_diff(self):
        return self._white_rating - self._black_rating
    @property
    def avg_elo(self):
        return (self._white_rating + self._black_rating) / 2
    def to_dict(self):
        return {
            "game_id": self.game_id,
            "rated": self.rated,
            "white_rating": self.white_rating,
            "black_rating": self.black_rating,
            "turns": self.turns,
            "winner": self.winner,
            "victory_status": self.victory_status,
            "moves": self.moves,
            "opening_eco": self.opening_eco,
            "opening_name": self.opening_name,
        }
    def summary(self):
        return (f"ván {self.game_id}: trắng {self.white_rating} vs đen {self.black_rating}, "
                f"{self.turns} nước, người thắng: {self.winner}")
    @classmethod
    def from_row(cls, row):
        required = ("id", "white_rating", "black_rating", "turns", "winner",
                    "victory_status", "moves", "opening_eco")
        for key in required:
            if is_missing(row.get(key)):
                raise InvalidChessDataError("thiếu thông tin cốt lõi", field=key)
        name = row.get("opening_name")
        return cls(
            game_id=row["id"],
            white_rating=row["white_rating"],
            black_rating=row["black_rating"],
            turns=row["turns"],
            winner=row["winner"],
            victory_status=row["victory_status"],
            moves=row["moves"],
            opening_eco=row["opening_eco"],
            opening_name="Unknown" if is_missing(name) else str(name),
            rated=to_bool(row.get("rated", False)),
        )
    def __repr__(self):
        return f"{type(self).__name__}({self.game_id})"

class RatedMatch(ChessMatch):
    def __init__(self, *args, **kwargs):
        kwargs.pop("rated", None)
        super().__init__(*args, rated=True, **kwargs)
    def expected_white_score(self):
        return 1 / (1 + 10 ** ((self.black_rating - self.white_rating) / 400))
    def summary(self):
        return super().summary() + f" | kỳ vọng elo của trắng: {self.expected_white_score():.2f}"

class ChessDataset:
    def __init__(self):
        self._matches = []
        self._errors = []
    def add(self, match):
        if not isinstance(match, ChessMatch):
            raise TypeError("chỉ nhận đối tượng chessmatch")
        self._matches.append(match)
    @property
    def errors(self):
        return list(self._errors)
    def load_from_dataframe(self, df):
        processed = 0
        for row in df.to_dict("records"):
            match_class = RatedMatch if to_bool(row.get("rated", False)) else ChessMatch
            try:
                match = match_class.from_row(row)
            except InvalidChessDataError as error:
                self._errors.append((row.get("id"), str(error)))
            else:
                self.add(match)
            finally:
                processed += 1
        return processed
    def to_dataframe(self):
        if not self._matches:
            return pd.DataFrame(columns=MATCH_COLUMNS)
        return pd.DataFrame([match.to_dict() for match in self._matches])
    def winner_counts(self):
        counts = {winner: 0 for winner in VALID_WINNERS}
        for match in self._matches:
            counts[match.winner] += 1
        return counts
    def __len__(self):
        return len(self._matches)
    def __iter__(self):
        return iter(self._matches)
    def __getitem__(self, index):
        return self._matches[index]