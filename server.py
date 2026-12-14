"""
Gemini Bridge (hosted): a remote MCP server so Claude can call Gemini.
Env vars:
  GEMINI_API_KEY  your Google AI Studio key (required)
  SECRET_PATH     long random string; becomes part of the URL (required)
  GEMINI_MODEL    optional, default gemini-2.5-flash
  PORT            set automatically by the host
Connector URL:  https://<your-app>.onrender.com/<SECRET_PATH>/mcp
"""
import os
import sys
import uuid

from google import genai
from google.genai import types
from mcp.server.fastmcp import FastMCP
from starlette.responses import PlainTextResponse

API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
SECRET = os.environ.get("SECRET_PATH", "").strip("/")
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

if not API_KEY or len(SECRET) < 16:
    sys.exit("Set GEMINI_API_KEY and a SECRET_PATH of at least 16 characters.")

mcp = FastMCP(
    "gemini-bridge",
    host="0.0.0.0",
    port=int(os.environ.get("PORT", "8000")),
    streamable_http_path=f"/{SECRET}/mcp",
    stateless_http=True,
)

_client = genai.Client(api_key=API_KEY)
_chats = {}


@mcp.custom_route("/", methods=["GET"])
async def health(request):
    return PlainTextResponse("ok")


def cfg(system=None, temperature=None, web_search=False):
    kw = {}
    if system:
        kw["system_instruction"] = system
    if temperature is not None:
        kw["temperature"] = temperature
    if web_search:
        kw["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    return types.GenerateContentConfig(**kw)


@mcp.tool()
def ask_gemini(prompt: str, model: str | None = None, system: str | None = None,
               temperature: float | None = None, web_search: bool = False) -> str:
    """Send a one-off prompt to Gemini and return its reply.
    Set web_search=true to let Gemini use Google Search."""
    try:
        r = _client.models.generate_content(
            model=model or DEFAULT_MODEL, contents=prompt,
            config=cfg(system, temperature, web_search))
        return r.text or "(no text returned)"
    except Exception as e:
        return f"Gemini error: {e}"


@mcp.tool()
def gemini_chat(message: str, session_id: str | None = None, model: str | None = None,
                system: str | None = None, web_search: bool = False) -> str:
    """Multi-turn chat with Gemini. Omit session_id to start; reuse the returned one to continue."""
    try:
        if not session_id or session_id not in _chats:
            session_id = session_id or uuid.uuid4().hex[:8]
            _chats[session_id] = _client.chats.create(
                model=model or DEFAULT_MODEL, config=cfg(system, None, web_search))
        r = _chats[session_id].send_message(message)
        return f"[session_id: {session_id}]\n\n{r.text or '(no text)'}"
    except Exception as e:
        return f"Gemini error: {e}"


@mcp.tool()
def list_gemini_models() -> str:
    """List Gemini models available to the API key."""
    try:
        names = [m.name.replace("models/", "") for m in _client.models.list()
                 if "generateContent" in (m.supported_actions or [])]
        return "\n".join(sorted(names))
    except Exception as e:
        return f"Gemini error: {e}"


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
