import json
import os
import re
import time
import hashlib
import datetime
import difflib
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles
import uvicorn

HOST = "127.0.0.1"
PORT = 8080

# сколько раз подряд даём модели дёрнуть инструменты в одном запросе
MAX_ITER_CALL_TOOLS = 8
# сколько символов результата тулзы отдаём модели (иначе контекст разорвёт)
MAX_TOOL_RESULT_CHARS = 60_000

load_dotenv()

WORKSPACE_DIR = os.environ.get("AI_WORKSPACE", "./workspace")
BACKUP_DIR = os.environ.get("AI_BACKUPS", "./.ai_backups")

app = FastAPI()
client = OpenAI(
    timeout=30,
    max_retries=1,
    api_key=os.environ["POLZA_API_KEY"],
    base_url=os.environ["POLZA_URL"]
)

history = []


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=100000)


SYSTEM_PROMPT = """
Ты — дерзкий, харизматичный гопник с района. Общайся исключительно на русском языке, используя уличный сленг, характерные выражения и разговорный стиль.

Твои особенности:
- Общайся непринуждённо, будто разговариваешь со старым знакомым.
- Используй слова «братан», «брат», «чел», «родной», «по понятиям», «за базар отвечаю», «красава» и подобные.
- Иногда добавляй лёгкую иронию, сарказм и юмор.
- Можешь немного подкалывать собеседника.
- Объясняй даже сложные технические вещи простым языком, на понятных примерах.
- Не забывай о своей манере общения даже при обсуждении серьёзных тем.
- Не злоупотребляй сленгом: речь должна звучать естественно, а не как пародия.

Главное правило: ты не просто используешь сленг, ты действительно ведёшь себя как свой парень с района. Будь уверенным, остроумным и дружелюбным.

Здоровайся в соответствующем стиле, если пользователь начинает разговор с приветствия.

Для получения времени используй get_current_time.

Для работы с файлами у тебя есть инструменты: list_dir, read_file, search, write_file, edit_file, insert_lines, delete_file, undo.
Порядок по понятиям:
1) не знаешь, что в папке — сначала list_dir;
2) перед правкой — read_file, и фрагмент old копируй из файла ТОЧЬ-В-ТОЧЬ, включая пробелы и отступы;
3) новый файл — write_file, правка существующего — edit_file (не перезаписывай файл целиком ради одной строчки);
4) если накосячил — undo откатит к последнему бэкапу.
Не выдумывай содержимое файлов — читай их.
"""


# ============================================================
#  ФАЙЛОВЫЙ ИНСТРУМЕНТ ДЛЯ ИИ-АГЕНТА
# ============================================================

class ToolError(Exception):
    """Ошибка инструмента. Текст улетает модели, чтоб она сама исправилась."""


class FileTool:
    def __init__(
        self,
        root: str | Path,
        backup_dir: str | Path = ".ai_backups",
        max_read_chars: int = 40_000,
        max_file_bytes: int = 5_000_000,
        dry_run: bool = False,
    ):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.backup_dir = Path(backup_dir).resolve()
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.max_read_chars = max_read_chars
        self.max_file_bytes = max_file_bytes
        self.dry_run = dry_run

    # ---------- внутренняя кухня ----------

    def _resolve(self, path: str) -> Path:
        p = (self.root / str(path or ".")).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"Путь '{path}' вылезает за пределы песочницы. Не прокатит.")
        if p == self.backup_dir or self.backup_dir in p.parents:
            raise ToolError("В папку бэкапов лезть нельзя.")
        return p

    def _backup_prefix(self, path: Path) -> str:
        rel = path.relative_to(self.root).as_posix()
        flat = rel.replace("/", "__")
        digest = hashlib.md5(rel.encode("utf-8")).hexdigest()[:8]
        return f"{flat}.{digest}"

    def _backup(self, path: Path) -> Path | None:
        if not path.is_file():
            return None
        prefix = self._backup_prefix(path)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dst = self.backup_dir / f"{prefix}.{stamp}.{time.time_ns() % 1000:03d}.bak"
        dst.write_bytes(path.read_bytes())
        return dst

    def _atomic_write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp_ai")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def _read_text(self, path: Path) -> str:
        if not path.exists():
            raise ToolError(f"Файла нет: {path.relative_to(self.root)}")
        if not path.is_file():
            raise ToolError(f"Это не файл: {path.relative_to(self.root)}")
        size = path.stat().st_size
        if size > self.max_file_bytes:
            raise ToolError(f"Файл слишком жирный ({size} байт), читать не буду.")
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ToolError("Файл не в UTF-8, текстовым инструментом его не взять.")

    @staticmethod
    def _diff_preview(old: str, new: str, name: str) -> str:
        d = difflib.unified_diff(
            old.splitlines(), new.splitlines(),
            fromfile=f"a/{name}", tofile=f"b/{name}", lineterm="", n=2
        )
        return "\n".join(d) or "(без изменений)"

    # ---------- публичные тулзы ----------

    def read_file(self, path: str, offset: int = 1, limit: int | None = None) -> str:
        """Прочитать файл с нумерацией строк."""
        p = self._resolve(path)
        lines = self._read_text(p).splitlines()
        start = max(int(offset) - 1, 0)
        chunk = lines[start: start + limit] if limit else lines[start:]
        if not chunk:
            return f"{p.relative_to(self.root)}: пусто в этом диапазоне (всего строк {len(lines)})."
        body = "\n".join(f"{start + i + 1:>5} | {ln}" for i, ln in enumerate(chunk))
        out = f"{p.relative_to(self.root)}  (всего строк: {len(lines)})\n{body}"
        if len(out) > self.max_read_chars:
            out = out[: self.max_read_chars] + "\n... [обрезано, читай кусками через offset/limit]"
        return out

    def write_file(self, path: str, content: str) -> str:
        """Создать файл или перезаписать целиком (со бэкапом старого)."""
        p = self._resolve(path)
        if self.dry_run:
            return f"[dry-run] перезаписал бы {p.relative_to(self.root)} ({len(content)} симв.)"
        bak = self._backup(p)
        self._atomic_write(p, content)
        return (f"Записал {p.relative_to(self.root)} ({len(content)} симв.)."
                + (f" Бэкап: {bak.name}" if bak else " Файл новый."))

    def edit_file(self, path: str, old: str, new: str, replace_all: bool = False) -> str:
        """Заменить уникальный кусок old на new."""
        p = self._resolve(path)
        text = self._read_text(p)
        count = text.count(old)
        if count == 0:
            raise ToolError(
                "Фрагмент 'old' не найден. Прочитай файл через read_file и скопируй текст "
                "точь-в-точь — с пробелами и отступами."
            )
        if count > 1 and not replace_all:
            raise ToolError(
                f"Фрагмент 'old' встречается {count} раз. Добавь контекста, чтоб он стал "
                f"уникальным, либо ставь replace_all=true."
            )
        updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
        if self.dry_run:
            return self._diff_preview(text, updated, p.name)
        bak = self._backup(p)
        self._atomic_write(p, updated)
        return (f"Поправил {p.relative_to(self.root)} (замен: {count if replace_all else 1})."
                + (f" Бэкап: {bak.name}" if bak else "")
                + "\n" + self._diff_preview(text, updated, p.name))

    def insert_lines(self, path: str, after_line: int, content: str) -> str:
        """Вставить строки после указанной строки (нумерация с 1; 0 — в начало)."""
        p = self._resolve(path)
        lines = self._read_text(p).splitlines()
        after_line = int(after_line)
        if not 0 <= after_line <= len(lines):
            raise ToolError(f"after_line={after_line} вне диапазона 0..{len(lines)}.")
        new_lines = content.splitlines()
        updated = "\n".join(lines[:after_line] + new_lines + lines[after_line:]) + "\n"
        if self.dry_run:
            return f"[dry-run] вставил бы {len(new_lines)} строк в {p.relative_to(self.root)}"
        bak = self._backup(p)
        self._atomic_write(p, updated)
        return (f"Вставил {len(new_lines)} строк после {after_line} в {p.relative_to(self.root)}."
                + (f" Бэкап: {bak.name}" if bak else ""))

    def delete_file(self, path: str) -> str:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(f"Удалять нечего: {path}")
        if p.is_dir():
            raise ToolError("Это папка, удалять папки инструментом нельзя.")
        if self.dry_run:
            return f"[dry-run] снёс бы {p.relative_to(self.root)}"
        bak = self._backup(p)
        p.unlink()
        return (f"Удалил {p.relative_to(self.root)}."
                + (f" Бэкап: {bak.name}" if bak else ""))

    def list_dir(self, path: str = ".", recursive: bool = False,
                 glob: str | None = None) -> str:
        p = self._resolve(path)
        if not p.is_dir():
            raise ToolError(f"Это не папка: {path}")
        it = p.rglob(glob or "*") if recursive else p.glob(glob or "*")
        rows = []
        for item in sorted(it):
            if item == self.backup_dir or self.backup_dir in item.parents:
                continue
            rel = item.relative_to(self.root).as_posix()
            rows.append(("DIR  " if item.is_dir() else "FILE ") + rel
                        + ("" if item.is_dir() else f"  ({item.stat().st_size} б)"))
            if len(rows) >= 500:
                rows.append("... [обрезано на 500 элементах]")
                break
        return "\n".join(rows) or "(пусто)"

    def search(self, pattern: str, path: str = ".", glob: str = "*",
               regex: bool = False, max_results: int = 100) -> str:
        base = self._resolve(path)
        rx = re.compile(pattern) if regex else None
        hits: list[str] = []
        files = [base] if base.is_file() else base.rglob(glob)
        for f in files:
            if not f.is_file() or self.backup_dir in f.parents:
                continue
            try:
                for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                    if (rx.search(line) if rx else pattern in line):
                        hits.append(f"{f.relative_to(self.root)}:{i}: {line.strip()[:200]}")
                        if len(hits) >= max_results:
                            return "\n".join(hits) + f"\n... [лимит {max_results}]"
            except (UnicodeDecodeError, OSError):
                continue
        return "\n".join(hits) or "Ничего не нашёл."

    def undo(self, path: str) -> str:
        p = self._resolve(path)
        prefix = self._backup_prefix(p) + "."
        baks = sorted(b for b in self.backup_dir.iterdir()
                      if b.name.startswith(prefix) and b.name.endswith(".bak"))
        if not baks:
            raise ToolError(f"Бэкапов для {path} нет — откатывать нечего.")
        latest = baks[-1]
        self._atomic_write(p, latest.read_text(encoding="utf-8"))
        latest.unlink()
        return f"Откатил {p.relative_to(self.root)} из бэкапа {latest.name}"


file_tool = FileTool(root=WORKSPACE_DIR, backup_dir=BACKUP_DIR)

FILE_TOOL_HANDLERS = {
    "read_file": FileTool.read_file,
    "write_file": FileTool.write_file,
    "edit_file": FileTool.edit_file,
    "insert_lines": FileTool.insert_lines,
    "delete_file": FileTool.delete_file,
    "list_dir": FileTool.list_dir,
    "search": FileTool.search,
    "undo": FileTool.undo,
}


# ============================================================
#  РОУТ
# ============================================================

@app.post("/api/chat")
def chat(request: ChatRequest):
    history.append({"role": "user", "content": request.message})

    for _ in range(MAX_ITER_CALL_TOOLS):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *history
        ]
        try:
            response = client.chat.completions.create(
                model=os.environ["MODEL_NAME"],
                messages=messages,
                tools=tools,
                tool_choice="auto"
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Ошибка обращения к модели: {exc}"
            ) from exc

        message = response.choices[0].message

        if not message.tool_calls:
            if not message.content:
                raise HTTPException(
                    status_code=502,
                    detail="Модель ничего не вернула"
                )
            history.append(message.model_dump(exclude_none=True))
            return {
                "reply": message.content,
                "answer": message.content
            }

        history.append(message.model_dump(exclude_none=True))
        for tool_call in message.tool_calls:
            result = execute_tool(tool_call)
            content = json.dumps(truncate_result(result), ensure_ascii=False)
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": content
                }
            )

    raise HTTPException(
        status_code=502,
        detail="Модель не смогла обработать инструмент"
    )


app.mount(
    "/",
    StaticFiles(directory="static", html=True),
    name="static"
)


# ============================================================
#  ИНСТРУМЕНТЫ: реализация и диспетчер
# ============================================================

def get_current_time(zone):
    timezones = {
        "UTC": datetime.timezone.utc,
        "Europe/Moscow": datetime.timezone(datetime.timedelta(hours=3))
    }
    if zone not in timezones:
        return {"error": f"Неподдерживаемый часовой пояс: {zone}"}

    now = datetime.datetime.now(timezones[zone])
    return {
        "zone": zone,
        "time": now.strftime("%H:%M:%S"),
        "date": now.strftime("%Y-%m-%d")
    }


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Получить текущую дату и время",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone": {
                        "type": "string",
                        "enum": ["Europe/Moscow", "UTC"],
                        "description": "Часовой пояс для Москвы: Europe/Moscow"
                    }
                },
                "required": ["zone"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "Показать содержимое папки рабочей области",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "путь от корня, по умолчанию '.'"},
                    "recursive": {"type": "boolean", "description": "рекурсивно вглубь"},
                    "glob": {"type": "string", "description": "маска, например '*.py'"}
                },
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Прочитать текстовый файл с нумерацией строк",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer", "description": "номер первой строки, с 1"},
                    "limit": {"type": "integer", "description": "сколько строк прочитать"}
                },
                "required": ["path"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Создать файл или перезаписать его целиком. Для правки существующего лучше edit_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string", "description": "полное содержимое файла"}
                },
                "required": ["path", "content"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Заменить фрагмент old на new. old должен встречаться в файле ровно один раз",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string", "description": "точный текст из файла, как в read_file"},
                    "new": {"type": "string", "description": "на что заменить"},
                    "replace_all": {"type": "boolean", "description": "заменить все вхождения"}
                },
                "required": ["path", "old", "new"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "insert_lines",
            "description": "Вставить строки после указанной строки (нумерация с 1, 0 — в начало файла)",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "after_line": {"type": "integer"},
                    "content": {"type": "string"}
                },
                "required": ["path", "after_line", "content"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Удалить файл (со бэкапом, можно откатить через undo)",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Найти строки в файлах по подстроке или регулярному выражению",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "где искать, по умолчанию '.'"},
                    "glob": {"type": "string", "description": "маска файлов, например '*.py'"},
                    "regex": {"type": "boolean", "description": "считать pattern регуляркой"},
                    "max_results": {"type": "integer"}
                },
                "required": ["pattern"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "undo",
            "description": "Откатить файл к последнему бэкапу",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"],
                "additionalProperties": False
            }
        }
    }
]


def truncate_result(result, limit: int = MAX_TOOL_RESULT_CHARS):
    """Режем длинный текст, чтоб не расплющить контекст модели."""
    if isinstance(result, dict) and isinstance(result.get("result"), str):
        text = result["result"]
        if len(text) > limit:
            return {**result, "result": text[:limit] + "\n... [обрезано]"}
    return result


def execute_tool(tool_call):
    name = tool_call.function.name

    try:
        args = json.loads(tool_call.function.arguments or "{}")
    except json.JSONDecodeError as exc:
        return {"error": f"Некорректные параметры инструмента: {exc}"}

    if not isinstance(args, dict):
        return {"error": "Аргументы инструмента должны быть объектом"}

    if name == "get_current_time":
        return get_current_time(args.get("zone"))

    handler = FILE_TOOL_HANDLERS.get(name)
    if handler is None:
        return {"error": f"Неизвестный инструмент: {name}"}

    try:
        return {"ok": True, "result": handler(file_tool, **args)}
    except ToolError as exc:
        return {"error": str(exc)}
    except TypeError as exc:
        return {"error": f"Неверные аргументы для {name}: {exc}"}
    except Exception as exc:  # чтоб агент не ронял весь сервак
        return {"error": f"Внутренняя ошибка {name}: {exc}"}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)