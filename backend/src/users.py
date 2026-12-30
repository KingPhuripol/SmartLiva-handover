"""Optional sign-in with the browser's own password box (HTTP Basic), and a log of who asked for what.

Off until ``python app.py --add-user NAME`` creates data/users.json. The password crosses the
network as plain text, so put HTTPS in front before other computers use it.
"""

import base64
import binascii
import datetime
import hashlib
import hmac
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

from src.config import BASE_DIR

USERS_PATH = BASE_DIR / "data" / "users.json"
AUDIT_PATH = BASE_DIR / "data" / "audit.jsonl"


def _hash(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()


def add_user(name: str, password: str, path: Optional[Path] = None) -> None:
    path = path or USERS_PATH
    if not name or ":" in name or len(password) < 8:
        raise ValueError("The name cannot be empty or contain ':', and the password needs 8 characters or more.")
    users: Dict[str, Dict[str, str]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    salt = os.urandom(16)
    users[name] = {"salt": salt.hex(), "hash": _hash(password, salt)}
    path.parent.mkdir(parents=True, exist_ok=True)
    # Readable by its owner only, from the moment it exists.
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        path.chmod(0o600)  # a file that was already there keeps its old mode otherwise
        json.dump(users, f, ensure_ascii=False, indent=1)


def sign_in_needed() -> bool:
    return USERS_PATH.exists()


def user_of(header: Optional[str]) -> Optional[str]:
    """The user's name when the Authorization header is right, otherwise None."""
    return _check(header or "", USERS_PATH, USERS_PATH.stat().st_mtime_ns)


@lru_cache(maxsize=256)  # scrypt is slow on purpose; a changed users file is a new key
def _check(header: str, path: Path, _version: int) -> Optional[str]:
    try:
        kind, _, value = header.partition(" ")
        name, _, password = base64.b64decode(value, validate=True).decode("utf-8").partition(":")
    except (binascii.Error, UnicodeDecodeError):
        return None
    user = json.loads(path.read_text(encoding="utf-8")).get(name)
    # An unknown name takes as long as a wrong password.
    given = _hash(password, bytes.fromhex(user["salt"]) if user else b"0" * 16)
    return name if kind.lower() == "basic" and user and hmac.compare_digest(given, user["hash"]) else None


def log(user: Optional[str], method: str, path: str, status: int) -> None:
    line = {"at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "user": user, "method": method, "path": path, "status": status}
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
