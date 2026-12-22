# MyAI · K.A.I.N.

K.A.I.N. is a Python desktop assistant with a webview interface, voice features, local workspace support and configurable model providers. Some features send requests to external services when configured.

## Getting started

Install Python and create a virtual environment. Activate it and install the dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python kain.py
```

On Windows, `start.bat` is also available. On Linux or macOS, activate with `source .venv/bin/activate`. Audio and desktop integration depend on operating system permissions and drivers.

## Configuration

Copy `.env.example` to `.env` when using external providers and fill in the local values. The application reads settings such as `OPENROUTER_API_KEY`, `FISH_API_KEY` and `FISH_VOICE_ID`. Never commit credentials or chat history.

## Project map

- `kain.py` is the application entry point.
- `ui/` contains interface assets.
- `knowledge/` and `workspace/` hold local application content.

## Project information

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

No project license has been specified yet. Check with the maintainers before reusing or distributing the project.
