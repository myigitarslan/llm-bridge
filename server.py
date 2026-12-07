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


# ---------------------------------------------------------------- images

import base64
import io
import pathlib
import uuid

from mcp.server.mcpserver import Image as MCPImage
from PIL import Image as PILImage

BASE_DIR = pathlib.Path(__file__).parent
OUT_DIR = pathlib.Path(os.environ.get("IMAGE_OUT_DIR", "/tmp/llm-bridge-out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_URL = os.environ.get("RENDER_EXTERNAL_URL", "").rstrip("/")
OPENAI_IMAGE_MODEL = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-2.6-sunburst")
GEMINI_IMAGE_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-3-pro-image")


async def _load_input(input_file: str, input_url: str) -> tuple[bytes, str]:
    if input_file:
        p = (BASE_DIR / input_file).resolve()
        if BASE_DIR.resolve() not in p.parents or not p.is_file():
            raise ValueError(f"input_file not found in the deployed repo: {input_file}")
        data = p.read_bytes()
    elif input_url:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            r = await client.get(input_url)
            r.raise_for_status()
            data = r.content
    else:
        raise ValueError("Give input_file (a path in the deployed repo) or input_url.")
    fmt = (PILImage.open(io.BytesIO(data)).format or "JPEG").lower()
    return data, "image/" + ("jpeg" if fmt in ("jpeg", "jpg", "mpo") else fmt)


def _save_and_preview(img_bytes: bytes, label: str) -> list:
    name = f"{label}-{uuid.uuid4().hex[:10]}.png"
    im = PILImage.open(io.BytesIO(img_bytes))
    im.save(OUT_DIR / name, format="PNG")
    w, h = im.size
    preview = im.convert("RGB")
    preview.thumbnail((1024, 1024))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=85)
    url = f"{PUBLIC_URL}/{PATH_TOKEN}/files/{name}" if PUBLIC_URL else f"/{PATH_TOKEN}/files/{name}"
    note = (
        f"Saved full-size image ({w}x{h}). Open: {url}\n"
        "Note: files live on the server's temporary disk and are lost when the free service sleeps or redeploys."
    )
    return [note, MCPImage(data=buf.getvalue(), format="jpeg")]


@mcp.tool()
async def edit_image(
    provider: str,
    prompt: str,
    input_file: str = "",
    input_url: str = "",
    model: str = "",
    size: str = "",
    quality: str = "high",
) -> list:
    """Edit a photo with OpenAI (GPT Image) or Gemini (Nano Banana). Returns a preview and a link to the full image.

    provider: 'openai' or 'gemini'.
    prompt: what to change and what to keep (be explicit about preserving identity).
    input_file: path of an image inside the deployed repo, e.g. 'inputs/portrait-01.jpg'.
    input_url: alternatively, a public URL of the image.
    model: optional; defaults to OPENAI_IMAGE_MODEL / GEMINI_IMAGE_MODEL.
    size: OpenAI only, e.g. '1024x1536' (portrait) or 'auto'. Gemini keeps the input aspect ratio.
    quality: OpenAI only: 'low' | 'medium' | 'high' | 'auto'.
    """
    p = provider.lower().strip()
    try:
        data, mime = await _load_input(input_file, input_url)
    except Exception as e:  # noqa: BLE001
        return [f"Input error: {e}"]

    if p == "openai":
        if not OPENAI_API_KEY:
            return [_missing("OPENAI_API_KEY")]
        use_model = model or OPENAI_IMAGE_MODEL
        form = {"model": use_model, "prompt": prompt, "n": "1"}
        if size:
            form["size"] = size
        if quality:
            form["quality"] = quality
        ext = mime.split("/")[-1]
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            r = await client.post(
                "https://api.openai.com/v1/images/edits",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                data=form,
                files={"image[]": (f"input.{ext}", data, mime)},
            )
        if r.status_code != 200:
            return [f"OpenAI error {r.status_code}: {r.text[:1500]}"]
        items = r.json().get("data") or []
        if not items or not items[0].get("b64_json"):
            return [f"OpenAI returned no image: {r.text[:800]}"]
        out = _save_and_preview(base64.b64decode(items[0]["b64_json"]), "openai")
        out[0] = f"[{use_model}] " + out[0]
        return out

    if p == "gemini":
        if not GEMINI_API_KEY:
            return [_missing("GEMINI_API_KEY")]
        use_model = model or GEMINI_IMAGE_MODEL
        body = {
            "contents": [{
                "role": "user",
                "parts": [
                    {"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}},
                    {"text": prompt},
                ],
            }],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
        }
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            r = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{use_model}:generateContent",
                headers={"x-goog-api-key": GEMINI_API_KEY},
                json=body,
            )
        if r.status_code != 200:
            return [f"Gemini error {r.status_code}: {r.text[:1500]}"]
        resp = r.json()
        parts = ((resp.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        imgs = [
            (pt.get("inlineData") or pt.get("inline_data"))
            for pt in parts
            if (pt.get("inlineData") or pt.get("inline_data")) and not pt.get("thought")
        ]
        texts = [pt["text"] for pt in parts if pt.get("text") and not pt.get("thought")]
        if not imgs:
            return [f"Gemini returned no image. Text: {' '.join(texts)[:800]} | raw: {str(resp)[:600]}"]
        out = _save_and_preview(base64.b64decode(imgs[-1]["data"]), "gemini")
        out[0] = f"[{resp.get('modelVersion', use_model)}] " + out[0]
        return out

    return ["provider must be 'openai' or 'gemini'"]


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


async def serve_file(request):
    from starlette.responses import FileResponse

    if request.path_params["token"] != PATH_TOKEN:
        return PlainTextResponse("not found", status_code=404)
    name = pathlib.Path(request.path_params["name"]).name
    f = OUT_DIR / name
    if not f.is_file():
        return PlainTextResponse("expired or not found", status_code=404)
    return FileResponse(f)


app.router.add_route("/{token}/files/{name}", serve_file, methods=["GET"])


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
