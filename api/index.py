from http.server import BaseHTTPRequestHandler
import json, os, urllib.request

URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"

def hablar(texto, cerrar=False):
    respuesta = {"outputSpeech": {"type": "PlainText", "text": texto}, "shouldEndSession": cerrar}
    if not cerrar:
        respuesta["reprompt"] = {"outputSpeech": {"type": "PlainText", "text": "¿Otra pregunta?"}}
    return {"version": "1.0", "response": respuesta}

def preguntar(consulta):
    cuerpo = {
        "systemInstruction": {"parts": [{"text": "Responde en español, máximo 3 frases, sin formato ni emojis."}]},
        "contents": [{"parts": [{"text": consulta}]}],
    }
    peticion = urllib.request.Request(URL, data=json.dumps(cuerpo).encode(), headers={
        "Content-Type": "application/json",
        "x-goog-api-key": os.environ["GEMINI_API_KEY"],
    })
    with urllib.request.urlopen(peticion, timeout=6) as r:
        partes = json.load(r)["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in partes)[:6000]

def procesar(evento):
    req = evento.get("request", {})
    if req.get("type") == "LaunchRequest":
        return hablar("Hola. Di pregunta, y luego lo que quieras saber.")
    if req.get("type") == "SessionEndedRequest":
        return {"version": "1.0", "response": {}}

    intent = req.get("intent", {})
    if intent.get("name") in ("AMAZON.StopIntent", "AMAZON.CancelIntent"):
        return hablar("Adiós.", True)

    prefijos = {"PreguntaIntent": "", "QueIntent": "qué ", "ComoIntent": "cómo ",
                "PorQueIntent": "por qué ", "QuienIntent": "quién "}
    nombre = intent.get("name")
    consulta = intent.get("slots", {}).get("consulta", {}).get("value")
    if nombre not in prefijos or not consulta:
        return hablar("Empieza con qué, cómo, por qué, quién o pregunta.")

    try:
        return hablar(preguntar(prefijos[nombre] + consulta))
    except Exception as e:
        print("Error Gemini:", repr(e))
        return hablar("No pude consultar a Gemini. Intenta otra vez.")

class handler(BaseHTTPRequestHandler):
    def responder(self, datos):
        cuerpo = json.dumps(datos).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        self.responder({"estado": "Endpoint activo"})

    def do_POST(self):
        largo = int(self.headers.get("Content-Length", 0))
        self.responder(procesar(json.loads(self.rfile.read(largo) or b"{}")))
