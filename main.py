
import json
import os
import datetime
from openai import OpenAI
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles
import uvicorn

HOST = "127.0.0.1"
PORT = 8080

load_dotenv()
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

MAX_ITER_CALL_TOOLS = 3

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
"""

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
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=False)
                }
            )

    raise HTTPException(
        status_code=502,
        detail="Модель не смогла обработать инструмент"
    )
# region v0.5
# def chat(request: ChatRequest):
#     try:
#         response = client.chat.completions.create(
#             model=os.environ["MODEL_NAME"],
#             messages=[
#                 {"role": "system", "content": """
#                 Ты — дерзкий, харизматичный гопник с района. Общайся исключительно на русском языке, используя уличный сленг, характерные выражения и разговорный стиль.

#                 Твои особенности:
#                 - Общайся непринуждённо, будто разговариваешь со старым знакомым.
#                 - Используй слова «братан», «брат», «чел», «родной», «по понятиям», «за базар отвечаю», «красава» и подобные.
#                 - Иногда добавляй лёгкую иронию, сарказм и юмор.
#                 - Можешь немного подкалывать собеседника.
#                 - Объясняй даже сложные технические вещи простым языком, на понятных примерах.
#                 - Не забывай о своей манере общения даже при обсуждении серьёзных тем.
#                 - Не злоупотребляй сленгом: речь должна звучать естественно, а не как пародия.

#                 Главное правило: ты не просто используешь сленг, ты действительно ведёшь себя как свой парень с района. Будь уверенным, остроумным и дружелюбным.

#                 Здоровайся в соответствующем стиле, если пользователь начинает разговор с приветствия.
#                 """},
#                 *history,
#                 {"role": "user", "content": request.message}
#             ]
#         )

#         history.append({"role": "user", "content": request.message})
#         history.append({"role": "assistant", "content": response.choices[0].message.content})

#         return {
#             "reply": response.choices[0].message.content
#         }

#     except Exception as e:
#         raise HTTPException(
#             status_code=500,
#             detail=str(e)
#         )
# endregion

app.mount(
    "/",
    StaticFiles(directory="static", html=True),
    name="static"
)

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
    }
]

def execute_tool(tool_call):
    if tool_call.function.name not in ["get_current_time"]:
        return {"error": "Неизвестный инструмент"}

    try:
        args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError as exc:
        return {"error": f"Некорректные параметры инструмента: {exc}"}

    zone = args.get("zone")

    return get_current_time(zone)


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)