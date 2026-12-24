import os
import re
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

SYSTEM_INSTRUCTION = (
    "Eres un asistente de voz conectado a Alexa. "
    "Responde siempre en español, en texto plano, sin markdown, sin emojis ni listas. "
    "Sé breve y directo: máximo 2 frases cortas para que suenen naturales en un Echo Dot."
)


def _clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_`#>-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or "No pude generar una respuesta."


def _alexa_response(
    speech: str,
    *,
    end_session: bool = False,
    reprompt: str = "¿Qué más quieres preguntar?",
) -> dict[str, Any]:
    response: dict[str, Any] = {
        "outputSpeech": {
            "type": "PlainText",
            "text": speech,
        },
        "shouldEndSession": end_session,
    }
    if not end_session:
        response["reprompt"] = {
            "outputSpeech": {
                "type": "PlainText",
                "text": reprompt,
            }
        }
    return {
        "version": "1.0",
        "response": response,
    }


async def _ask_gemini(question: str) -> str:
    if not GEMINI_API_KEY:
        return "Falta configurar la variable GEMINI_API_KEY en Vercel."

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    payload = {
        "systemInstruction": {
            "parts": [{"text": SYSTEM_INSTRUCTION}]
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": question}],
            }
        ],
        "generationConfig": {
            "temperature": 0.6,
            "maxOutputTokens": 180,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=6.5) as client:
            resp = await client.post(
                url,
                params={"key": GEMINI_API_KEY},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException:
        return "Gemini tardó demasiado en responder. Intenta con una pregunta más corta."
    except httpx.HTTPError:
        return "Hubo un error al consultar a Gemini. Revisa tu clave o el modelo."

    candidates = data.get("candidates") or []
    if not candidates:
        return "No recibí respuesta de Gemini."

    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    raw_text = " ".join(
        p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")
    )
    return _clean_for_speech(raw_text)


@app.post("/api/index")
@app.post("/alexa-gemini")
async def alexa_webhook(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(_alexa_response("No entendí la solicitud.", end_session=True))

    req = body.get("request") or {}
    req_type = req.get("type", "")

    if req_type == "LaunchRequest":
        return JSONResponse(
            _alexa_response(
                "Listo, estoy conectado a Gemini. ¿Qué quieres preguntar?",
                end_session=False,
            )
        )

    if req_type == "IntentRequest":
        intent = req.get("intent") or {}
        intent_name = intent.get("name", "")

        if intent_name in {"AMAZON.StopIntent", "AMAZON.CancelIntent"}:
            return JSONResponse(_alexa_response("Hasta luego.", end_session=True))

        if intent_name == "AMAZON.HelpIntent":
            return JSONResponse(
                _alexa_response(
                    "Puedes decirme, por ejemplo: dime qué es un semáforo en sistemas operativos.",
                    end_session=False,
                )
            )

        slots = intent.get("slots") or {}
        question_slot = slots.get("question") or {}
        question = (question_slot.get("value") or "").strip()

        if not question:
            return JSONResponse(
                _alexa_response(
                    "No alcancé a escuchar tu pregunta. ¿Puedes repetirla?",
                    end_session=False,
                )
            )

        answer = await _ask_gemini(question)
        return JSONResponse(_alexa_response(answer, end_session=False))

    if req_type == "SessionEndedRequest":
        return JSONResponse({"version": "1.0", "response": {}})

    return JSONResponse(_alexa_response("Listo.", end_session=True))