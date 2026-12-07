"""LLM Bridge: an MCP server that lets Claude consult OpenAI (ChatGPT) and Google Gemini.

Tools
- ask_chatgpt: send a prompt to an OpenAI model (Responses API)
- ask_gemini: send a prompt to a Gemini model, optionally with a YouTube or file URL
- list_models: list the model IDs an API key can use

Auth: the MCP endpoint lives at /<MCP_PATH_TOKEN>/mcp, so only someone who knows the
token (i.e. the connector URL) can call it. Keep that URL private.
"""

import os

import httpx
import uvicorn
from starlette.responses import PlainTextResponse
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-6.2-astra")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-pro-preview")
PATH_TOKEN = os.environ.get("MCP_PATH_TOKEN", "")
TIMEOUT = httpx.Timeout(float(os.environ.get("LLM_TIMEOUT_SECONDS", "300")), connect=15.0)

if len(PATH_TOKEN) < 24:
    raise SystemExit("MCP_PATH_TOKEN must be set to a random string of 24+ characters.")

mcp = MCPServer(
    name="llm-bridge",
    instructions=(
        "Consult OpenAI (ChatGPT) or Google Gemini models. Use for second opinions, "
        "cross-checking an analysis, or Gemini's video/YouTube understanding. "
        "Each call is stateless: include all needed context in the prompt."
    ),
)


def _missing(name: str) -> str:
    return f"{name} is not set on the server. Add it in the Render dashboard (Environment) and redeploy."


@mcp.tool()
async def ask_chatgpt(
    prompt: str,
    system: str = "",
    model: str = "",
    reasoning_effort: str = "",
) -> str:
    """Ask an OpenAI model. Returns its text answer.

    prompt: the full question, with all context the model needs (it sees nothing else).
    system: optional instructions (role, tone, format).
    model: optional model ID; defaults to the server's OPENAI_MODEL. Use list_models to see options.
    reasoning_effort: optional 'low' | 'medium' | 'high' for reasoning models.
    """
    if not OPENAI_API_KEY:
        return _missing("OPENAI_API_KEY")
    body: dict = {"model": model or OPENAI_MODEL, "input": prompt}
    if system:
        body["instructions"] = system
    if reasoning_effort:
        body["reasoning"] = {"effort": reasoning_effort}
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        r = await client.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            json=body,
        )
    if r.status_code != 200:
        return f"OpenAI error {r.status_code}: {r.text[:1500]}"
    data = r.json()
    texts = [
        c.get("text", "")
        for item in data.get("output", [])
        if item.get("type") == "message"
        for c in item.get("content", [])
        if c.get("type") == "output_text"
    ]
    answer = "\n".join(t for t in texts if t).strip() or data.get("output_text", "")
    return f"[{data.get('model', body['model'])}]\n{answer or '(empty response)'}"


@mcp.tool()
async def ask_gemini(
    prompt: str,
    system: str = "",
    model: str = "",
    media_url: str = "",
    media_mime_type: str = "",
) -> str:
    """Ask a Google Gemini model. Returns its text answer.

    prompt: the full question, with all context the model needs (it sees nothing else).
    system: optional instructions (role, tone, format).
    model: optional model ID; defaults to the server's GEMINI_MODEL. Use list_models to see options.
    media_url: optional public YouTube URL (or Gemini file URI) for Gemini to watch/read alongside the prompt.
    media_mime_type: optional MIME type for media_url when it is not YouTube (e.g. 'application/pdf').
    """
    if not GEMINI_API_KEY:
        return _missing("GEMINI_API_KEY")
    parts: list[dict] = []
    if media_url:
        fd: dict = {"file_uri": media_url}
        if media_mime_type:
            fd["mime_type"] = media_mime_type
        parts.append({"file_data": fd})
    parts.append({"text": prompt})
    body: dict = {"contents": [{"role": "user", "parts": parts}]}
    if system:
        body["system_instruction"] = {"parts": [{"text": system}]}
    use_model = model or GEMINI_MODEL
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        r = await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{use_model}:generateContent",
            headers={"x-goog-api-key": GEMINI_API_KEY},
            json=body,
        )
    if r.status_code != 200:
        return f"Gemini error {r.status_code}: {r.text[:1500]}"
    data = r.json()
    cands = data.get("candidates") or []
    if not cands:
        return f"Gemini returned no answer: {str(data.get('promptFeedback', data))[:1000]}"
    texts = [
        p.get("text", "")
        for p in cands[0].get("content", {}).get("parts", [])
        if not p.get("thought")
    ]
    answer = "\n".join(t for t in texts if t).strip()
    return f"[{data.get('modelVersion', use_model)}]\n{answer or '(empty response, finishReason=' + str(cands[0].get('finishReason')) + ')'}"


@mcp.tool()
async def list_models(provider: str) -> str:
    """List model IDs available to the server's API key. provider: 'openai' or 'gemini'."""
    p = provider.lower().strip()
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
        if p == "openai":
            if not OPENAI_API_KEY:
                return _missing("OPENAI_API_KEY")
            r = await client.get(
                "https://api.openai.com/v1/models",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            )
            if r.status_code != 200:
                return f"OpenAI error {r.status_code}: {r.text[:800]}"
            ids = sorted(m["id"] for m in r.json().get("data", []))
        elif p == "gemini":
            if not GEMINI_API_KEY:
                return _missing("GEMINI_API_KEY")
            r = await client.get(
                "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000",
                headers={"x-goog-api-key": GEMINI_API_KEY},
            )
            if r.status_code != 200:
                return f"Gemini error {r.status_code}: {r.text[:800]}"
            ids = sorted(
                m["name"].removeprefix("models/")
                for m in r.json().get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])
            )
        else:
            return "provider must be 'openai' or 'gemini'"
    default = OPENAI_MODEL if p == "openai" else GEMINI_MODEL
    return f"Default: {default}\n" + "\n".join(ids)


app = mcp.streamable_http_app(
    streamable_http_path=f"/{PATH_TOKEN}/mcp",
    stateless_http=True,
    json_response=True,
    host="0.0.0.0",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


async def health(_request):
    return PlainTextResponse("llm-bridge ok")


app.router.add_route("/", health, methods=["GET", "HEAD"])


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
