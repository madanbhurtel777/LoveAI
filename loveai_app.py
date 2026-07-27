"""
====================================================================
 LoveAI — single-file edition
====================================================================
A self-contained ChatGPT-style AI assistant with a personalization
layer (relationship timeline, anniversary countdown, love letters,
compliments) and long-term memory.

WHY SINGLE FILE
----------------
This trades the modular clean-architecture layout (React app +
FastAPI service layer + Postgres/Redis/vector DB) for one Python
file you can run with `python loveai_app.py`. It uses:
  - FastAPI for the HTTP + WebSocket API
  - SQLite (stdlib) for persistence — no external DB server needed
  - Vanilla JS/CSS embedded as a Python string for the frontend —
    no Node/Vite build step needed
  - httpx to call any OpenAI-compatible chat completions endpoint
    (OpenAI itself, Ollama, LM Studio, vLLM, etc.)

WHAT'S DELIBERATELY OUT OF SCOPE (see the chat message for why)
------------------------------------------------------------------
Document/PDF chat, image OCR, RAG/vector search, an admin panel,
and OAuth login all need extra services or heavy dependencies that
don't make sense crammed into one file. This file is a solid,
working core you can grow from.

SETUP
------
    pip install fastapi uvicorn[standard] "PyJWT>=2" httpx

RUN
----
    # Point at any OpenAI-compatible endpoint. Examples:
    #   OpenAI:   API_BASE_URL=https://api.openai.com/v1  API_KEY=sk-...
    #   Ollama:   API_BASE_URL=http://localhost:11434/v1  API_KEY=ollama
    export API_BASE_URL="http://localhost:11434/v1"
    export API_KEY="ollama"
    export DEFAULT_MODEL="llama3"
    export JWT_SECRET="change-me-to-a-long-random-string"

    python loveai_app.py

Then open http://localhost:8000
====================================================================
"""

import os
import json
import time
import sqlite3
import secrets
import hashlib
import asyncio
from datetime import datetime, date, timedelta, timezone
from contextlib import contextmanager
from typing import Optional, List

import httpx
import jwt
from fastapi import FastAPI, HTTPException, Depends, WebSocket, WebSocketDisconnect, Header
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, EmailStr, Field

# ====================================================================
# CONFIG
# ====================================================================
DB_PATH = os.environ.get("LOVEAI_DB_PATH", "loveai.db")
JWT_SECRET = os.environ.get("JWT_SECRET", "dev-secret-change-me")
JWT_ALGO = "HS256"
JWT_EXPIRE_HOURS = int(os.environ.get("JWT_EXPIRE_HOURS", "168"))  # 7 days

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:11434/v1").rstrip("/")
API_KEY = os.environ.get("API_KEY", "ollama")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "llama3.2:latest")

PERSONALITIES = {
    "friendly": "You are LoveAI, a warm, friendly, supportive companion. Keep replies natural and encouraging.",
    "romantic": "You are LoveAI, a tender, affectionate, romantic companion. Speak warmly and sweetly, like someone who cares deeply, while staying respectful.",
    "funny": "You are LoveAI, a witty, playful companion who loves jokes and lighthearted banter, while still being genuinely helpful.",
    "professional": "You are LoveAI, a concise, professional assistant. Prioritize clarity and usefulness over small talk.",
}

# ====================================================================
# DATABASE
# ====================================================================
@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_db() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS settings (
                user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                personality TEXT NOT NULL DEFAULT 'friendly',
                language TEXT NOT NULL DEFAULT 'en',
                theme TEXT NOT NULL DEFAULT 'dark',
                model TEXT NOT NULL DEFAULT 'llama3',
                temperature REAL NOT NULL DEFAULT 0.8,
                max_tokens INTEGER NOT NULL DEFAULT 1024,
                anniversary_date TEXT,
                auto_memory INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL DEFAULT 'New chat',
                pinned INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS relationship_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                description TEXT,
                event_date TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS love_letters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


# ====================================================================
# SECURITY — password hashing (stdlib PBKDF2, no extra deps) + JWT
# ====================================================================
def hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
    return digest.hex(), salt


def verify_password(password: str, salt: str, expected_hash: str) -> bool:
    digest, _ = hash_password(password, salt)
    return secrets.compare_digest(digest, expected_hash)


def create_token(user_id: int) -> str:
    payload = {
        "sub": str(user_id),
        "exp": datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRE_HOURS),
        "iat": datetime.now(timezone.utc),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGO)


def decode_token(token: str) -> int:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGO])
        return int(payload["sub"])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


def get_current_user_id(authorization: Optional[str] = Header(None)) -> int:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    return decode_token(authorization.split(" ", 1)[1])


def get_user_id_from_ws_token(token: str) -> int:
    return decode_token(token)


# ====================================================================
# PYDANTIC SCHEMAS
# ====================================================================
class RegisterIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=200)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class ConversationCreate(BaseModel):
    title: Optional[str] = "New chat"


class ConversationRename(BaseModel):
    title: str


class MemoryCreate(BaseModel):
    key: str
    value: str


class SettingsUpdate(BaseModel):
    personality: Optional[str] = None
    language: Optional[str] = None
    theme: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    anniversary_date: Optional[str] = None
    auto_memory: Optional[bool] = None


class RelationshipEventCreate(BaseModel):
    title: str
    description: Optional[str] = None
    event_date: str  # ISO date YYYY-MM-DD


class LoveLetterRequest(BaseModel):
    tone: Optional[str] = "romantic"
    occasion: Optional[str] = None


class ComplimentRequest(BaseModel):
    mood: Optional[str] = "sweet"


# ====================================================================
# AI PROVIDER — works with any OpenAI-compatible /chat/completions API
# ====================================================================
async def call_ai_complete(messages: list, model: str, temperature: float, max_tokens: int) -> str:
    """Non-streaming call. Used for love letters, compliments, memory extraction."""
    if not API_BASE_URL:
        return "(AI provider not configured — set API_BASE_URL and API_KEY.)"

    url = f"{API_BASE_URL}/chat/completions"

    print("DEBUG URL:", url)
    print("DEBUG MODEL:", model)

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                url,
                headers=headers,
                json=payload
            )

            resp.raise_for_status()
            data = resp.json()

            return data["choices"][0]["message"]["content"]

    except Exception as exc:
        return f"(AI request failed: {exc})"


async def stream_ai_complete(messages: list, model: str, temperature: float, max_tokens: int):
    """Streaming generator for Ollama."""

    url = "http://localhost:11434/v1/chat/completions"

    headers = {
        "Content-Type": "application/json"
    }

    payload = {
        "model": "llama3.2:latest",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST",
                url,
                headers=headers,
                json=payload
            ) as resp:

                resp.raise_for_status()

                async for line in resp.aiter_lines():

                    if line.startswith("data: "):

                        data = line.replace("data: ", "")

                        if data == "[DONE]":
                            break

                        try:
                            obj = json.loads(data)

                            text = obj["choices"][0]["delta"].get("content")

                            if text:
                                yield text

                        except Exception:
                            continue

    except Exception as exc:
        yield f"(AI stream failed: {exc})"

async def extract_memories(user_message: str, assistant_reply: str, model: str) -> list:
    """Best-effort automatic memory extraction. Returns a list of {key, value} dicts."""
    prompt = (
        "Extract any durable personal facts about the user from this exchange "
        "(name, birthday, favorite foods, hobbies, favorite movies, important dates, "
        "preferences). Respond ONLY with a JSON array of objects like "
        '[{"key": "favorite_food", "value": "sushi"}]. If nothing durable was shared, '
        "respond with an empty JSON array []."
    )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"User said: {user_message}\nAssistant replied: {assistant_reply}"},
    ]
    raw = await call_ai_complete(messages, model=model, temperature=0.0, max_tokens=300)
    try:
        start = raw.find("[")
        end = raw.rfind("]") + 1
        facts = json.loads(raw[start:end])
        return [f for f in facts if isinstance(f, dict) and "key" in f and "value" in f]
    except Exception:
        return []


# ====================================================================
# FASTAPI APP
# ====================================================================
app = FastAPI(title="LoveAI")


@app.on_event("startup")
def on_startup():
    init_db()


# ---------------------------- AUTH ----------------------------------
@app.post("/api/register")
def register(body: RegisterIn):
    with get_db() as db:
        existing = db.execute("SELECT id FROM users WHERE email = ?", (body.email,)).fetchone()
        if existing:
            raise HTTPException(status_code=400, detail="Email already registered")
        pw_hash, salt = hash_password(body.password)
        now = datetime.now(timezone.utc).isoformat()
        cur = db.execute(
            "INSERT INTO users (name, email, password_hash, password_salt, created_at) VALUES (?, ?, ?, ?, ?)",
            (body.name, body.email, pw_hash, salt, now),
        )
        user_id = cur.lastrowid
        db.execute("INSERT INTO settings (user_id, model) VALUES (?, ?)", (user_id, DEFAULT_MODEL))
    token = create_token(user_id)
    return {"token": token, "user": {"id": user_id, "name": body.name, "email": body.email}}

@app.post("/api/login")
def login(body: LoginIn):
    with get_db() as db:
        row = db.execute("SELECT * FROM users WHERE email = ?", (body.email,)).fetchone()
        if not row or not verify_password(body.password, row["password_salt"], row["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_token(row["id"])
    return {"token": token, "user": {"id": row["id"], "name": row["name"], "email": row["email"]}}


@app.get("/api/me")
def me(user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        row = db.execute("SELECT id, name, email FROM users WHERE id = ?", (user_id,)).fetchone()
        settings = db.execute("SELECT * FROM settings WHERE user_id = ?", (user_id,)).fetchone()
    return {"user": dict(row), "settings": dict(settings) if settings else None}


# ------------------------ CONVERSATIONS ------------------------------
@app.get("/api/conversations")
def list_conversations(user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM conversations WHERE user_id = ? ORDER BY pinned DESC, id DESC", (user_id,)
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/conversations")
def create_conversation(body: ConversationCreate, user_id: int = Depends(get_current_user_id)):
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO conversations (user_id, title, created_at) VALUES (?, ?, ?)",
            (user_id, body.title or "New chat", now),
        )
    return {"id": cur.lastrowid, "title": body.title, "pinned": 0, "created_at": now}


@app.patch("/api/conversations/{conv_id}")
def rename_conversation(conv_id: int, body: ConversationRename, user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        _assert_owns_conversation(db, conv_id, user_id)
        db.execute("UPDATE conversations SET title = ? WHERE id = ?", (body.title, conv_id))
    return {"ok": True}


@app.post("/api/conversations/{conv_id}/pin")
def pin_conversation(conv_id: int, user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        row = _assert_owns_conversation(db, conv_id, user_id)
        db.execute("UPDATE conversations SET pinned = ? WHERE id = ?", (0 if row["pinned"] else 1, conv_id))
    return {"ok": True}


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: int, user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        _assert_owns_conversation(db, conv_id, user_id)
        db.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
    return {"ok": True}


@app.get("/api/conversations/{conv_id}/messages")
def get_messages(conv_id: int, user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        _assert_owns_conversation(db, conv_id, user_id)
        rows = db.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC", (conv_id,)
        ).fetchall()
    return [dict(r) for r in rows]


@app.delete("/api/messages/{message_id}")
def delete_message(message_id: int, user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        row = db.execute(
            """SELECT m.* FROM messages m
               JOIN conversations c ON c.id = m.conversation_id
               WHERE m.id = ? AND c.user_id = ?""",
            (message_id, user_id),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Message not found")
        db.execute("DELETE FROM messages WHERE id = ?", (message_id,))
    return {"ok": True}


def _assert_owns_conversation(db, conv_id: int, user_id: int):
    row = db.execute(
        "SELECT * FROM conversations WHERE id = ? AND user_id = ?", (conv_id, user_id)
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return row


# ---------------------------- MEMORY ---------------------------------
@app.get("/api/memories")
def list_memories(user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        rows = db.execute("SELECT * FROM memories WHERE user_id = ? ORDER BY id DESC", (user_id,)).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/memories")
def add_memory(body: MemoryCreate, user_id: int = Depends(get_current_user_id)):
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO memories (user_id, key, value, created_at) VALUES (?, ?, ?, ?)",
            (user_id, body.key, body.value, now),
        )
    return {"id": cur.lastrowid, "key": body.key, "value": body.value}


@app.put("/api/memories/{memory_id}")
def edit_memory(memory_id: int, body: MemoryCreate, user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        row = db.execute("SELECT * FROM memories WHERE id = ? AND user_id = ?", (memory_id, user_id)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Memory not found")
        db.execute("UPDATE memories SET key = ?, value = ? WHERE id = ?", (body.key, body.value, memory_id))
    return {"ok": True}


@app.delete("/api/memories/{memory_id}")
def delete_memory(memory_id: int, user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        row = db.execute("SELECT * FROM memories WHERE id = ? AND user_id = ?", (memory_id, user_id)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Memory not found")
        db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    return {"ok": True}


# --------------------------- SETTINGS ---------------------------------
@app.patch("/api/settings")
def update_settings(body: SettingsUpdate, user_id: int = Depends(get_current_user_id)):
    fields = {k: v for k, v in body.dict().items() if v is not None}
    if not fields:
        return {"ok": True}
    if "auto_memory" in fields:
        fields["auto_memory"] = 1 if fields["auto_memory"] else 0
    set_clause = ", ".join(f"{k} = ?" for k in fields)
    with get_db() as db:
        db.execute(f"UPDATE settings SET {set_clause} WHERE user_id = ?", (*fields.values(), user_id))
    return {"ok": True}


# ------------------------- RELATIONSHIP --------------------------------
@app.get("/api/relationship/timeline")
def list_timeline(user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM relationship_events WHERE user_id = ? ORDER BY event_date ASC", (user_id,)
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/relationship/timeline")
def add_timeline_event(body: RelationshipEventCreate, user_id: int = Depends(get_current_user_id)):
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO relationship_events (user_id, title, description, event_date, created_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, body.title, body.description, body.event_date, now),
        )
    return {"id": cur.lastrowid}


@app.delete("/api/relationship/timeline/{event_id}")
def delete_timeline_event(event_id: int, user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM relationship_events WHERE id = ? AND user_id = ?", (event_id, user_id)
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Event not found")
        db.execute("DELETE FROM relationship_events WHERE id = ?", (event_id,))
    return {"ok": True}


@app.get("/api/relationship/countdown")
def anniversary_countdown(user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        row = db.execute("SELECT anniversary_date FROM settings WHERE user_id = ?", (user_id,)).fetchone()
    if not row or not row["anniversary_date"]:
        return {"configured": False}
    try:
        anniv = datetime.strptime(row["anniversary_date"], "%Y-%m-%d").date()
    except ValueError:
        return {"configured": False}
    today = date.today()
    next_anniv = anniv.replace(year=today.year)
    if next_anniv < today:
        next_anniv = anniv.replace(year=today.year + 1)
    days_left = (next_anniv - today).days
    years_together = next_anniv.year - anniv.year
    return {
        "configured": True,
        "anniversary_date": row["anniversary_date"],
        "days_until_next": days_left,
        "next_anniversary": next_anniv.isoformat(),
        "years_together_next": years_together,
    }


@app.post("/api/relationship/love-letter")
async def generate_love_letter(body: LoveLetterRequest, user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        settings = db.execute("SELECT * FROM settings WHERE user_id = ?", (user_id,)).fetchone()
        memories = db.execute("SELECT key, value FROM memories WHERE user_id = ?", (user_id,)).fetchall()
    memory_context = "; ".join(f"{m['key']}: {m['value']}" for m in memories) or "no saved details yet"
    occasion = body.occasion or "just because"
    prompt = (
        f"Write a short, heartfelt, {body.tone} love letter for the occasion: {occasion}. "
        f"Use these known personal details naturally where relevant, without listing them mechanically: {memory_context}. "
        "Keep it under 200 words, sincere, and not cliché."
    )
    content = await call_ai_complete(
        [{"role": "user", "content": prompt}],
        model=settings["model"] if settings else DEFAULT_MODEL,
        temperature=0.9,
        max_tokens=400,
    )
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO love_letters (user_id, content, created_at) VALUES (?, ?, ?)",
            (user_id, content, now),
        )
    return {"id": cur.lastrowid, "content": content}


@app.get("/api/relationship/love-letters")
def list_love_letters(user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM love_letters WHERE user_id = ? ORDER BY id DESC", (user_id,)
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/relationship/compliment")
async def generate_compliment(body: ComplimentRequest, user_id: int = Depends(get_current_user_id)):
    with get_db() as db:
        settings = db.execute("SELECT * FROM settings WHERE user_id = ?", (user_id,)).fetchone()
    prompt = f"Give one short, genuine, {body.mood} compliment (1-2 sentences), warm but not over the top."
    content = await call_ai_complete(
        [{"role": "user", "content": prompt}],
        model=settings["model"] if settings else DEFAULT_MODEL,
        temperature=1.0,
        max_tokens=80,
    )
    return {"content": content}


# ------------------------------ CHAT (WS) -------------------------------
@app.websocket("/ws/chat/{conv_id}")
async def chat_ws(websocket: WebSocket, conv_id: int, token: str):
    try:
        user_id = get_user_id_from_ws_token(token)
    except HTTPException:
        await websocket.close(code=4401)
        return

    with get_db() as db:
        conv = db.execute(
            "SELECT * FROM conversations WHERE id = ? AND user_id = ?", (conv_id, user_id)
        ).fetchone()
    if not conv:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            user_text = data.get("message", "").strip()
            if not user_text:
                continue

            with get_db() as db:
                now = datetime.now(timezone.utc).isoformat()
                db.execute(
                    "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
                    (conv_id, user_text, now),
                )
                settings = db.execute("SELECT * FROM settings WHERE user_id = ?", (user_id,)).fetchone()
                memories = db.execute("SELECT key, value FROM memories WHERE user_id = ?", (user_id,)).fetchall()
                history = db.execute(
                    "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                    (conv_id,),
                ).fetchall()

            personality_key = settings["personality"] if settings else "friendly"
            system_prompt = PERSONALITIES.get(personality_key, PERSONALITIES["friendly"])
            if memories:
                mem_text = "; ".join(f"{m['key']}: {m['value']}" for m in memories)
                system_prompt += f"\n\nKnown facts about the user (use naturally, don't recite as a list): {mem_text}"

            chat_messages = [{"role": "system", "content": system_prompt}]
            chat_messages += [{"role": r["role"], "content": r["content"]} for r in history]

            model = settings["model"] if settings else DEFAULT_MODEL
            temperature = settings["temperature"] if settings else 0.8
            max_tokens = settings["max_tokens"] if settings else 1024

            full_reply = ""
            async for chunk in stream_ai_complete(chat_messages, model, temperature, max_tokens):
                full_reply += chunk
                await websocket.send_json({"type": "chunk", "content": chunk})

            with get_db() as db:
                now = datetime.now(timezone.utc).isoformat()
                db.execute(
                    "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
                    (conv_id, full_reply, now),
                )
                # auto-title new conversations from the first message
                count = db.execute(
                    "SELECT COUNT(*) c FROM messages WHERE conversation_id = ?", (conv_id,)
                ).fetchone()["c"]
                if count == 2:
                    title = (user_text[:40] + "...") if len(user_text) > 40 else user_text
                    db.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, conv_id))

            await websocket.send_json({"type": "done"})

            if settings and settings["auto_memory"]:
                facts = await extract_memories(user_text, full_reply, model)
                if facts:
                    with get_db() as db:
                        now = datetime.now(timezone.utc).isoformat()
                        for f in facts:
                            db.execute(
                                "INSERT INTO memories (user_id, key, value, created_at) VALUES (?, ?, ?, ?)",
                                (user_id, str(f["key"])[:100], str(f["value"])[:500], now),
                            )
                    await websocket.send_json({"type": "memories_updated"})

    except WebSocketDisconnect:
        pass


# ====================================================================
# FRONTEND (embedded single-page app)
# ====================================================================
FRONTEND_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>LoveAI</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/9.1.6/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/atom-one-dark.min.css">
<style>
  :root {
    --bg: #0f1115; --panel: #171a21; --panel2: #1f232c; --text: #e8e8ea;
    --muted: #8b8f9a; --accent: #ff5d8f; --accent2: #7c6dff; --border: #2a2e38;
  }
  [data-theme="light"] {
    --bg: #f6f6f9; --panel: #ffffff; --panel2: #f0f0f5;
    --text: #1a1a1f; --muted: #666a76; --border: #e2e2ea;
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family: -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  #app { display:flex; height:100vh; }
  .hidden { display:none !important; }

  /* ---------- Auth screen ---------- */
  #auth-screen { flex:1; display:flex; align-items:center; justify-content:center; }
  .auth-card { background:var(--panel); border:1px solid var(--border); border-radius:16px; padding:32px; width:340px; }
  .auth-card h1 { margin:0 0 4px; background:linear-gradient(90deg,var(--accent),var(--accent2)); -webkit-background-clip:text; background-clip:text; color:transparent; }
  .auth-card p { color:var(--muted); margin-top:0; }
  .auth-card input { width:100%; padding:10px 12px; margin:6px 0; border-radius:8px; border:1px solid var(--border); background:var(--panel2); color:var(--text); }
  .auth-card button { width:100%; padding:10px; margin-top:10px; border:none; border-radius:8px; background:var(--accent); color:#fff; font-weight:600; cursor:pointer; }
  .auth-card .switch { margin-top:14px; text-align:center; font-size:13px; color:var(--muted); cursor:pointer; }
  .auth-error { color:#ff6b6b; font-size:13px; min-height:16px; }

  /* ---------- Sidebar ---------- */
  #sidebar { width:270px; background:var(--panel); border-right:1px solid var(--border); display:flex; flex-direction:column; }
  #sidebar .brand { padding:16px; font-weight:700; font-size:18px; background:linear-gradient(90deg,var(--accent),var(--accent2)); -webkit-background-clip:text; background-clip:text; color:transparent; }
  #sidebar button.new-chat { margin:0 12px 8px; padding:10px; border-radius:8px; border:1px solid var(--border); background:var(--panel2); color:var(--text); cursor:pointer; }
  #conv-search { margin:0 12px 8px; padding:8px 10px; border-radius:8px; border:1px solid var(--border); background:var(--panel2); color:var(--text); }
  #conv-list { flex:1; overflow-y:auto; padding:0 8px; }
  .conv-item { padding:9px 10px; border-radius:8px; margin-bottom:4px; cursor:pointer; font-size:13.5px; color:var(--text); display:flex; justify-content:space-between; align-items:center; gap:6px; }
  .conv-item:hover { background:var(--panel2); }
  .conv-item.active { background:var(--panel2); border:1px solid var(--accent); }
  .conv-title { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex:1; }
  .conv-actions span { cursor:pointer; opacity:0.6; margin-left:4px; }
  .conv-actions span:hover { opacity:1; }
  #sidebar .nav-tabs { display:flex; border-top:1px solid var(--border); }
  #sidebar .nav-tabs button { flex:1; background:none; border:none; color:var(--muted); padding:12px 4px; cursor:pointer; font-size:12px; }
  #sidebar .nav-tabs button.active { color:var(--accent); }

  /* ---------- Main area ---------- */
  #main { flex:1; display:flex; flex-direction:column; min-width:0; }
  #topbar { display:flex; justify-content:space-between; align-items:center; padding:10px 18px; border-bottom:1px solid var(--border); }
  #topbar .user { font-size:13px; color:var(--muted); }
  #topbar button { background:var(--panel2); border:1px solid var(--border); color:var(--text); border-radius:8px; padding:6px 10px; cursor:pointer; margin-left:6px; }

  #chat-window { flex:1; overflow-y:auto; padding:20px; }
  .msg { max-width:720px; margin:0 auto 18px; display:flex; gap:10px; }
  .msg .avatar { width:28px; height:28px; border-radius:50%; flex-shrink:0; display:flex; align-items:center; justify-content:center; font-size:13px; font-weight:700; }
  .msg.user .avatar { background:var(--accent2); color:#fff; }
  .msg.assistant .avatar { background:var(--accent); color:#fff; }
  .bubble { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:10px 14px; line-height:1.55; font-size:14.5px; flex:1; }
  .bubble pre { overflow-x:auto; border-radius:8px; padding:10px; }
  .msg-actions { display:flex; gap:10px; margin-top:6px; font-size:12px; color:var(--muted); }
  .msg-actions span { cursor:pointer; }
  .msg-actions span:hover { color:var(--accent); }

  #composer { padding:14px 18px 20px; border-top:1px solid var(--border); }
  #composer-inner { max-width:720px; margin:0 auto; display:flex; gap:8px; background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:8px; }
  #composer textarea { flex:1; resize:none; border:none; background:transparent; color:var(--text); font-size:14.5px; padding:8px; font-family:inherit; }
  #composer textarea:focus { outline:none; }
  #composer button { background:var(--accent); border:none; color:#fff; border-radius:10px; padding:0 16px; cursor:pointer; font-weight:600; }
  #composer button:disabled { opacity:0.5; cursor:default; }

  /* ---------- Panels: memory / relationship / settings ---------- */
  .panel { flex:1; overflow-y:auto; padding:24px; max-width:760px; margin:0 auto; width:100%; }
  .panel h2 { margin-top:0; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:14px; }
  .card h3 { margin:0 0 8px; font-size:14px; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }
  .row { display:flex; gap:8px; margin-bottom:8px; }
  .row input, .row select, .row textarea { flex:1; padding:8px 10px; border-radius:8px; border:1px solid var(--border); background:var(--panel2); color:var(--text); font-family:inherit; }
  .row button { padding:8px 14px; border-radius:8px; border:none; background:var(--accent); color:#fff; cursor:pointer; }
  .list-item { display:flex; justify-content:space-between; align-items:center; padding:8px 0; border-bottom:1px solid var(--border); font-size:13.5px; }
  .list-item:last-child { border-bottom:none; }
  .list-item .del { color:var(--muted); cursor:pointer; }
  .list-item .del:hover { color:#ff6b6b; }
  .countdown-big { font-size:40px; font-weight:800; background:linear-gradient(90deg,var(--accent),var(--accent2)); -webkit-background-clip:text; background-clip:text; color:transparent; }
  .letter-box { white-space:pre-wrap; background:var(--panel2); border-radius:10px; padding:14px; margin-top:10px; font-size:14px; line-height:1.6; }
</style>
</head>
<body data-theme="dark">
<div id="app">

  <!-- ============ AUTH SCREEN ============ -->
  <div id="auth-screen">
    <div class="auth-card">
      <h1>LoveAI</h1>
      <p id="auth-subtitle">Sign in to continue</p>
      <div id="auth-error" class="auth-error"></div>
      <input id="reg-name" class="hidden" placeholder="Name" />
      <input id="auth-email" placeholder="Email" />
      <input id="auth-password" type="password" placeholder="Password" />
      <button id="auth-submit">Sign In</button>
      <div class="switch" id="auth-switch">No account? Register</div>
    </div>
  </div>

  <!-- ============ MAIN APP ============ -->
  <div id="main-app" class="hidden" style="display:flex; flex:1;">
    <div id="sidebar">
      <div class="brand">💗 LoveAI</div>
      <button class="new-chat" id="new-chat-btn">+ New chat</button>
      <input id="conv-search" placeholder="Search conversations..." />
      <div id="conv-list"></div>
      <div class="nav-tabs">
        <button class="tab-btn active" data-tab="chat">Chat</button>
        <button class="tab-btn" data-tab="memory">Memory</button>
        <button class="tab-btn" data-tab="relationship">Us</button>
        <button class="tab-btn" data-tab="settings">Settings</button>
      </div>
    </div>

    <div id="main">
      <div id="topbar">
        <div class="user" id="topbar-user"></div>
        <div>
          <button id="theme-toggle">🌙/☀️</button>
          <button id="logout-btn">Log out</button>
        </div>
      </div>

      <!-- CHAT TAB -->
      <div id="tab-chat" class="tab-content" style="display:flex; flex-direction:column; flex:1; min-height:0;">
        <div id="chat-window"></div>
        <div id="composer">
          <div id="composer-inner">
            <textarea id="composer-input" rows="1" placeholder="Message LoveAI..."></textarea>
            <button id="send-btn">Send</button>
          </div>
        </div>
      </div>

      <!-- MEMORY TAB -->
      <div id="tab-memory" class="tab-content panel hidden">
        <h2>Memory Manager</h2>
        <div class="card">
          <h3>Add a memory</h3>
          <div class="row">
            <input id="mem-key" placeholder="Key (e.g. favorite_food)" />
            <input id="mem-value" placeholder="Value (e.g. sushi)" />
            <button id="mem-add-btn">Add</button>
          </div>
        </div>
        <div class="card"><h3>Saved memories</h3><div id="mem-list"></div></div>
      </div>

      <!-- RELATIONSHIP TAB -->
      <div id="tab-relationship" class="tab-content panel hidden">
        <h2>Us 💕</h2>

        <div class="card">
          <h3>Anniversary Countdown</h3>
          <div class="row">
            <input id="anniv-date" type="date" />
            <button id="anniv-save-btn">Save date</button>
          </div>
          <div id="countdown-display" style="margin-top:10px;"></div>
        </div>

        <div class="card">
          <h3>Relationship Timeline</h3>
          <div class="row">
            <input id="tl-title" placeholder="Title (e.g. First date)" />
            <input id="tl-date" type="date" />
            <button id="tl-add-btn">Add</button>
          </div>
          <div id="tl-list"></div>
        </div>

        <div class="card">
          <h3>Love Letter Generator</h3>
          <div class="row">
            <select id="letter-tone">
              <option value="romantic">Romantic</option>
              <option value="sweet">Sweet</option>
              <option value="playful">Playful</option>
              <option value="poetic">Poetic</option>
            </select>
            <input id="letter-occasion" placeholder="Occasion (optional)" />
            <button id="letter-gen-btn">Generate</button>
          </div>
          <div id="letter-output"></div>
        </div>

        <div class="card">
          <h3>Compliment Me</h3>
          <button id="compliment-btn" style="padding:8px 14px; border-radius:8px; border:none; background:var(--accent); color:#fff; cursor:pointer;">Generate compliment</button>
          <div id="compliment-output" class="letter-box hidden"></div>
        </div>
      </div>

      <!-- SETTINGS TAB -->
      <div id="tab-settings" class="tab-content panel hidden">
        <h2>Settings</h2>
        <div class="card">
          <h3>Personality</h3>
          <select id="set-personality">
            <option value="friendly">Friendly</option>
            <option value="romantic">Romantic</option>
            <option value="funny">Funny</option>
            <option value="professional">Professional</option>
          </select>
        </div>
        <div class="card">
          <h3>Model</h3>
          <input id="set-model" placeholder="model name, e.g. llama3" />
          <div class="row" style="margin-top:8px;">
            <label style="flex:1; font-size:13px; color:var(--muted);">Temperature
              <input id="set-temp" type="number" step="0.1" min="0" max="2" />
            </label>
            <label style="flex:1; font-size:13px; color:var(--muted);">Max tokens
              <input id="set-max-tokens" type="number" step="1" min="1" />
            </label>
          </div>
        </div>
        <div class="card">
          <h3>Language</h3>
          <select id="set-language">
            <option value="en">English</option>
            <option value="ja">日本語</option>
            <option value="ne">नेपाली</option>
            <option value="hi">हिन्दी</option>
            <option value="zh">中文</option>
            <option value="ko">한국어</option>
            <option value="es">Español</option>
            <option value="fr">Français</option>
            <option value="de">Deutsch</option>
            <option value="ar">العربية</option>
          </select>
        </div>
        <div class="card">
          <h3>Memory</h3>
          <label style="font-size:13px; color:var(--muted);">
            <input type="checkbox" id="set-auto-memory" /> Automatically extract memories from chat
          </label>
        </div>
        <button id="settings-save-btn" style="padding:10px 16px; border-radius:8px; border:none; background:var(--accent); color:#fff; cursor:pointer;">Save settings</button>
      </div>
    </div>
  </div>
</div>

<script>
const API = "";
let TOKEN = localStorage.getItem("loveai_token") || null;
let CURRENT_USER = null;
let CURRENT_CONV = null;
let CONVERSATIONS = [];
let WS = null;
let AUTH_MODE = "login";

// ---------- helpers ----------
function authHeaders() { return { "Authorization": "Bearer " + TOKEN, "Content-Type": "application/json" }; }
async function api(path, opts = {}) {
  const res = await fetch(API + path, { ...opts, headers: { ...authHeaders(), ...(opts.headers||{}) } });
  if (!res.ok) { const e = await res.json().catch(()=>({detail:res.statusText})); throw new Error(e.detail || "Request failed"); }
  return res.status === 204 ? null : res.json();
}
function renderMarkdown(text) {
  const html = marked.parse(text || "");
  return html;
}
function escapeHtml(s){ return (s||"").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }

// ---------- auth ----------
document.getElementById("auth-switch").onclick = () => {
  AUTH_MODE = AUTH_MODE === "login" ? "register" : "login";
  document.getElementById("reg-name").classList.toggle("hidden", AUTH_MODE !== "register");
  document.getElementById("auth-submit").textContent = AUTH_MODE === "login" ? "Sign In" : "Create account";
  document.getElementById("auth-subtitle").textContent = AUTH_MODE === "login" ? "Sign in to continue" : "Create your account";
  document.getElementById("auth-switch").textContent = AUTH_MODE === "login" ? "No account? Register" : "Have an account? Sign in";
  document.getElementById("auth-error").textContent = "";
};

document.getElementById("auth-submit").onclick = async () => {
  const email = document.getElementById("auth-email").value.trim();
  const password = document.getElementById("auth-password").value;
  const errEl = document.getElementById("auth-error");
  errEl.textContent = "";
  try {
    let data;
    if (AUTH_MODE === "login") {
      const res = await fetch("/api/login", { method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({email, password}) });
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Login failed");
    } else {
      const name = document.getElementById("reg-name").value.trim();
      const res = await fetch("/api/register", { method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({name, email, password}) });
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Registration failed");
    }
    TOKEN = data.token;
    localStorage.setItem("loveai_token", TOKEN);
    CURRENT_USER = data.user;
    await bootApp();
  } catch (e) {
    errEl.textContent = e.message;
  }
};

document.getElementById("logout-btn").onclick = () => {
  localStorage.removeItem("loveai_token");
  location.reload();
};

async function bootApp() {
  document.getElementById("auth-screen").classList.add("hidden");
  document.getElementById("main-app").classList.remove("hidden");
  document.getElementById("main-app").style.display = "flex";
  document.getElementById("topbar-user").textContent = CURRENT_USER ? `Hi, ${CURRENT_USER.name}` : "";
  await loadConversations();
  await loadSettingsIntoForm();
  if (CONVERSATIONS.length) { selectConversation(CONVERSATIONS[0].id); }
  else { await newChat(); }
}

// ---------- tabs ----------
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".tab-btn").forEach(b=>b.classList.remove("active"));
    btn.classList.add("active");
    document.querySelectorAll(".tab-content").forEach(t=>t.classList.add("hidden"));
    document.getElementById("tab-" + btn.dataset.tab).classList.remove("hidden");
    if (btn.dataset.tab === "memory") loadMemories();
    if (btn.dataset.tab === "relationship") { loadTimeline(); loadCountdown(); }
  };
});

// ---------- theme ----------
document.getElementById("theme-toggle").onclick = () => {
  const body = document.body;
  const next = body.getAttribute("data-theme") === "dark" ? "light" : "dark";
  body.setAttribute("data-theme", next);
};

// ---------- conversations ----------
async function loadConversations() {
  CONVERSATIONS = await api("/api/conversations");
  renderConvList();
}
function renderConvList(filter="") {
  const el = document.getElementById("conv-list");
  el.innerHTML = "";
  CONVERSATIONS.filter(c => c.title.toLowerCase().includes(filter.toLowerCase())).forEach(c => {
    const div = document.createElement("div");
    div.className = "conv-item" + (c.id === CURRENT_CONV ? " active" : "");
    div.innerHTML = `<span class="conv-title">${c.pinned ? "📌 " : ""}${escapeHtml(c.title)}</span>
      <span class="conv-actions">
        <span title="Rename" data-act="rename">✏️</span>
        <span title="Pin" data-act="pin">📌</span>
        <span title="Delete" data-act="del">🗑️</span>
      </span>`;
    div.onclick = (e) => {
      if (e.target.dataset.act) return;
      selectConversation(c.id);
    };
    div.querySelector('[data-act="rename"]').onclick = async (e) => {
      e.stopPropagation();
      const title = prompt("Rename conversation", c.title);
      if (title) { await api(`/api/conversations/${c.id}`, {method:"PATCH", body: JSON.stringify({title})}); await loadConversations(); }
    };
    div.querySelector('[data-act="pin"]').onclick = async (e) => {
      e.stopPropagation();
      await api(`/api/conversations/${c.id}/pin`, {method:"POST"});
      await loadConversations();
    };
    div.querySelector('[data-act="del"]').onclick = async (e) => {
      e.stopPropagation();
      if (confirm("Delete this conversation?")) { await api(`/api/conversations/${c.id}`, {method:"DELETE"}); if (CURRENT_CONV === c.id) CURRENT_CONV=null; await loadConversations(); if(!CURRENT_CONV && CONVERSATIONS.length) selectConversation(CONVERSATIONS[0].id); }
    };
    el.appendChild(div);
  });
}
document.getElementById("conv-search").oninput = (e) => renderConvList(e.target.value);
document.getElementById("new-chat-btn").onclick = newChat;

async function newChat() {
  const conv = await api("/api/conversations", {method:"POST", body: JSON.stringify({title:"New chat"})});
  await loadConversations();
  selectConversation(conv.id);
}

async function selectConversation(id) {
  CURRENT_CONV = id;
  renderConvList(document.getElementById("conv-search").value);
  const messages = await api(`/api/conversations/${id}/messages`);
  const win = document.getElementById("chat-window");
  win.innerHTML = "";
  messages.forEach(m => appendMessage(m.role, m.content, m.id));
  win.scrollTop = win.scrollHeight;
  connectWS(id);
}

function connectWS(convId) {
  if (WS) { WS.close(); }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  WS = new WebSocket(`${proto}://${location.host}/ws/chat/${convId}?token=${TOKEN}`);
  let currentBubble = null;
  WS.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (data.type === "chunk") {
      if (!currentBubble) currentBubble = appendMessage("assistant", "");
      currentBubble.dataset.raw = (currentBubble.dataset.raw || "") + data.content;
      currentBubble.querySelector(".bubble").innerHTML = renderMarkdown(currentBubble.dataset.raw);
      hljs.highlightAll();
      document.getElementById("chat-window").scrollTop = 999999;
    } else if (data.type === "done") {
      currentBubble = null;
      document.getElementById("send-btn").disabled = false;
    } else if (data.type === "memories_updated") {
      // silently refresh if memory tab is open later
    }
  };
}

function appendMessage(role, content, id) {
  const win = document.getElementById("chat-window");
  const wrap = document.createElement("div");
  wrap.className = "msg " + role;
  wrap.dataset.raw = content;
  wrap.dataset.id = id || "";
  wrap.innerHTML = `<div class="avatar">${role === "user" ? "🧑" : "💗"}</div>
    <div style="flex:1;">
      <div class="bubble">${renderMarkdown(content)}</div>
      <div class="msg-actions">
        <span data-act="copy">Copy</span>
        ${role === "user" ? '<span data-act="edit">Edit</span>' : '<span data-act="regen">Regenerate</span>'}
        <span data-act="del">Delete</span>
      </div>
    </div>`;
  wrap.querySelector('[data-act="copy"]').onclick = () => navigator.clipboard.writeText(wrap.dataset.raw);
  wrap.querySelector('[data-act="del"]').onclick = async () => {
    if (wrap.dataset.id) await api(`/api/messages/${wrap.dataset.id}`, {method:"DELETE"});
    wrap.remove();
  };
  if (role === "user") {
    wrap.querySelector('[data-act="edit"]').onclick = () => {
      document.getElementById("composer-input").value = wrap.dataset.raw;
      document.getElementById("composer-input").focus();
    };
  } else {
    wrap.querySelector('[data-act="regen"]').onclick = () => {
      // simple regenerate: resend last user message
      const msgs = [...document.querySelectorAll(".msg.user")];
      if (msgs.length) sendMessage(msgs[msgs.length-1].dataset.raw, true);
    };
  }
  win.appendChild(wrap);
  win.scrollTop = win.scrollHeight;
  hljs.highlightAll();
  return wrap;
}

// ---------- composer ----------
const input = document.getElementById("composer-input");
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); document.getElementById("send-btn").click(); }
});
document.getElementById("send-btn").onclick = () => sendMessage(input.value);

function sendMessage(text, skipAppendUser=false) {
  text = (text || "").trim();
  if (!text || !WS || WS.readyState !== 1) return;
  if (!skipAppendUser) appendMessage("user", text);
  input.value = "";
  document.getElementById("send-btn").disabled = true;
  WS.send(JSON.stringify({message: text}));
}

// ---------- memory tab ----------
async function loadMemories() {
  const mems = await api("/api/memories");
  const el = document.getElementById("mem-list");
  el.innerHTML = mems.length ? "" : '<p style="color:var(--muted)">No memories yet.</p>';
  mems.forEach(m => {
    const div = document.createElement("div");
    div.className = "list-item";
    div.innerHTML = `<span><b>${escapeHtml(m.key)}</b>: ${escapeHtml(m.value)}</span><span class="del">🗑️</span>`;
    div.querySelector(".del").onclick = async () => { await api(`/api/memories/${m.id}`, {method:"DELETE"}); loadMemories(); };
    el.appendChild(div);
  });
}
document.getElementById("mem-add-btn").onclick = async () => {
  const key = document.getElementById("mem-key").value.trim();
  const value = document.getElementById("mem-value").value.trim();
  if (!key || !value) return;
  await api("/api/memories", {method:"POST", body: JSON.stringify({key, value})});
  document.getElementById("mem-key").value = ""; document.getElementById("mem-value").value = "";
  loadMemories();
};

// ---------- relationship tab ----------
async function loadCountdown() {
  const data = await api("/api/relationship/countdown");
  const el = document.getElementById("countdown-display");
  if (!data.configured) { el.innerHTML = '<p style="color:var(--muted)">Set your anniversary date above.</p>'; return; }
  el.innerHTML = `<div class="countdown-big">${data.days_until_next} days</div>
    <p style="color:var(--muted)">until your ${ordinal(data.years_together_next)} anniversary (${data.next_anniversary})</p>`;
}
function ordinal(n){ const s=["th","st","nd","rd"], v=n%100; return n+(s[(v-20)%10]||s[v]||s[0]); }
document.getElementById("anniv-save-btn").onclick = async () => {
  const anniversary_date = document.getElementById("anniv-date").value;
  if (!anniversary_date) return;
  await api("/api/settings", {method:"PATCH", body: JSON.stringify({anniversary_date})});
  loadCountdown();
};

async function loadTimeline() {
  const events = await api("/api/relationship/timeline");
  const el = document.getElementById("tl-list");
  el.innerHTML = events.length ? "" : '<p style="color:var(--muted)">No events yet.</p>';
  events.forEach(ev => {
    const div = document.createElement("div");
    div.className = "list-item";
    div.innerHTML = `<span><b>${escapeHtml(ev.title)}</b> — ${ev.event_date}</span><span class="del">🗑️</span>`;
    div.querySelector(".del").onclick = async () => { await api(`/api/relationship/timeline/${ev.id}`, {method:"DELETE"}); loadTimeline(); };
    el.appendChild(div);
  });
}
document.getElementById("tl-add-btn").onclick = async () => {
  const title = document.getElementById("tl-title").value.trim();
  const event_date = document.getElementById("tl-date").value;
  if (!title || !event_date) return;
  await api("/api/relationship/timeline", {method:"POST", body: JSON.stringify({title, event_date})});
  document.getElementById("tl-title").value = "";
  loadTimeline();
};

document.getElementById("letter-gen-btn").onclick = async () => {
  const tone = document.getElementById("letter-tone").value;
  const occasion = document.getElementById("letter-occasion").value;
  const out = document.getElementById("letter-output");
  out.innerHTML = '<p style="color:var(--muted)">Writing...</p>';
  const data = await api("/api/relationship/love-letter", {method:"POST", body: JSON.stringify({tone, occasion})});
  out.innerHTML = `<div class="letter-box">${escapeHtml(data.content)}</div>`;
};

document.getElementById("compliment-btn").onclick = async () => {
  const out = document.getElementById("compliment-output");
  out.classList.remove("hidden");
  out.textContent = "Thinking...";
  const data = await api("/api/relationship/compliment", {method:"POST", body: JSON.stringify({mood:"sweet"})});
  out.textContent = data.content;
};

// ---------- settings tab ----------
async function loadSettingsIntoForm() {
  const me = await api("/api/me");
  const s = me.settings;
  if (!s) return;
  document.getElementById("set-personality").value = s.personality;
  document.getElementById("set-model").value = s.model;
  document.getElementById("set-temp").value = s.temperature;
  document.getElementById("set-max-tokens").value = s.max_tokens;
  document.getElementById("set-language").value = s.language;
  document.getElementById("set-auto-memory").checked = !!s.auto_memory;
  if (s.anniversary_date) document.getElementById("anniv-date").value = s.anniversary_date;
}
document.getElementById("settings-save-btn").onclick = async () => {
  const body = {
    personality: document.getElementById("set-personality").value,
    model: document.getElementById("set-model").value,
    temperature: parseFloat(document.getElementById("set-temp").value),
    max_tokens: parseInt(document.getElementById("set-max-tokens").value),
    language: document.getElementById("set-language").value,
    auto_memory: document.getElementById("set-auto-memory").checked,
  };
  await api("/api/settings", {method:"PATCH", body: JSON.stringify(body)});
  alert("Settings saved.");
};

// ---------- boot ----------
(async function init() {
  if (TOKEN) {
    try { const me = await api("/api/me"); CURRENT_USER = me.user; await bootApp(); }
    catch (e) { localStorage.removeItem("loveai_token"); }
  }
})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return FRONTEND_HTML


# ====================================================================
# ENTRYPOINT
# ====================================================================
if __name__ == "__main__":
    import uvicorn
    init_db()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
