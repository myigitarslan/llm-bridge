# llm-bridge

An MCP server that lets Claude consult OpenAI (ChatGPT) and Google Gemini models.

Tools: `ask_chatgpt`, `ask_gemini` (with an optional YouTube/file URL), `list_models`.

## Environment variables (set in Render)

| Name | Required | Purpose |
| --- | --- | --- |
| `MCP_PATH_TOKEN` | yes | Random 24+ character secret; the MCP endpoint is `/<token>/mcp` |
| `OPENAI_API_KEY` | for ChatGPT | OpenAI API key |
| `GEMINI_API_KEY` | for Gemini | Google AI Studio API key |
| `OPENAI_MODEL` | no | Default OpenAI model (default `gpt-6.2-astra`) |
| `GEMINI_MODEL` | no | Default Gemini model (default `gemini-3.1-pro-preview`) |

## Connect to Claude

Add a custom connector in claude.ai with the URL `https://<service>.onrender.com/<MCP_PATH_TOKEN>/mcp`.
Anyone with that URL can spend your API credits, so keep it private and set spending limits on both API keys.

## Run locally

```
pip install -r requirements.txt
MCP_PATH_TOKEN=... OPENAI_API_KEY=... GEMINI_API_KEY=... python server.py
```
