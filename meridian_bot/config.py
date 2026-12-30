import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    telegram_token: str = field(repr=False)
    openai_key: str = field(repr=False)
    model: str = "gpt-6-luna"
    allowed_users: frozenset[int] = frozenset()
    timeout: float = 30
    max_message_chars: int = 4000
    db_path: Path = ROOT / "data/meridian.sqlite3"

    @classmethod
    def load(cls, require_keys: bool = True) -> "Settings":
        load_dotenv(ROOT / ".env", override=False)
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if require_keys and (not token or not key):
            raise ValueError("Заполните TELEGRAM_BOT_TOKEN и OPENAI_API_KEY в локальном .env.")
        try:
            allowed = frozenset(
                int(x.strip()) for x in os.getenv("ALLOWED_USER_IDS", "").split(",") if x.strip()
            )
            timeout = float(os.getenv("API_TIMEOUT_SECONDS", "30"))
            max_chars = int(os.getenv("MAX_MESSAGE_CHARS", "4000"))
        except ValueError:
            raise ValueError("Проверьте числовые настройки .env, значения не выводятся.") from None
        if not 5 <= timeout <= 120 or not 100 <= max_chars <= 8000:
            raise ValueError("Допустимы timeout 5–120 секунд и длина сообщения 100–8000.")
        model = os.getenv("OPENAI_MODEL", "gpt-6-luna").strip()
        if not model:
            raise ValueError("OPENAI_MODEL не должен быть пустым.")
        db = Path(os.getenv("DB_PATH", "data/meridian.sqlite3"))
        return cls(token, key, model, allowed, timeout, max_chars, ROOT / db)
