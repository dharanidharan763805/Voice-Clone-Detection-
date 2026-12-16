"""Tiny, safe account system (SQLite + PBKDF2). One private folder per user.

    users/accounts.db          usernames, salts, password hashes (never plain passwords)
    users/<uid>/history/...    that user's scan history
    users/<uid>/feedback/...   that user's personal learning memory + clips

The folder name is a random id, never the username, so a username can never point outside its folder.
"""
import hashlib
import hmac
import os
import re
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD = 8
ITERATIONS = 200_000
MAX_FAILS, LOCK_SECONDS = 5, 60


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)


class Accounts:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "accounts.db"
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY COLLATE NOCASE, uid TEXT UNIQUE, "
                      "salt BLOB, hash BLOB, created TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS attempts (username TEXT PRIMARY KEY COLLATE NOCASE, "
                      "fails INTEGER, locked_until REAL)")

    def _conn(self):
        c = sqlite3.connect(self.db, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def user_dir(self, uid):
        if not re.fullmatch(r"[0-9a-f]{16}", uid):
            raise ValueError("bad user id")
        return self.root / uid

    # ------------------------------------------------------------------ sign up
    def create(self, username, password):
        """Returns (ok, uid_or_message)."""
        username = (username or "").strip()
        if not NAME_RE.match(username):
            return False, "Username: 3-32 letters, numbers, dot, dash or underscore."
        if len(password or "") < MIN_PASSWORD:
            return False, f"Password must be at least {MIN_PASSWORD} characters."
        salt, uid = os.urandom(16), uuid.uuid4().hex[:16]
        try:
            with self._conn() as c:
                c.execute("INSERT INTO users VALUES (?,?,?,?,?)",
                          (username, uid, salt, _hash(password, salt), time.strftime("%Y-%m-%d %H:%M")))
        except sqlite3.IntegrityError:
            return False, "That username is taken."
        self.user_dir(uid).mkdir(parents=True, exist_ok=True)
        return True, uid

    # ------------------------------------------------------------------ sign in
    def login(self, username, password):
        """Returns (ok, uid_or_message). Locks the name for a minute after 5 wrong passwords."""
        username = (username or "").strip()
        with self._conn() as c:
            a = c.execute("SELECT * FROM attempts WHERE username=?", (username,)).fetchone()
            if a and a["locked_until"] and a["locked_until"] > time.time():
                return False, f"Too many wrong passwords. Try again in {int(a['locked_until'] - time.time())} s."
            u = c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
            # always hash, so "unknown user" and "wrong password" take the same time
            salt = u["salt"] if u else b"\0" * 16
            ok = hmac.compare_digest(_hash(password or "", salt), u["hash"] if u else b"\0" * 32) and u is not None
            if ok:
                c.execute("DELETE FROM attempts WHERE username=?", (username,))
                return True, u["uid"]
            fails = (a["fails"] if a else 0) + 1
            locked = time.time() + LOCK_SECONDS if fails >= MAX_FAILS else 0
            c.execute("INSERT OR REPLACE INTO attempts VALUES (?,?,?)",
                      (username, 0 if locked else fails, locked))
            return False, "Wrong username or password."

    def name_of(self, uid):
        with self._conn() as c:
            r = c.execute("SELECT username FROM users WHERE uid=?", (uid,)).fetchone()
        return r["username"] if r else None

    # ------------------------------------------------------------------ delete (privacy)
    def delete(self, uid):
        """Remove the account AND all of that user's data."""
        d = self.user_dir(uid)
        with self._conn() as c:
            c.execute("DELETE FROM users WHERE uid=?", (uid,))
        shutil.rmtree(d, ignore_errors=True)
