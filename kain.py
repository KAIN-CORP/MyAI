"""
K.A.I.N. — Kain's AI Interface Node
Full local autonomous desktop agent with computer powers, voice interaction,
automatic task-based model routing, and Claude-style interface.
"""
from __future__ import annotations

import base64, ctypes, json, math, os, re, shutil, subprocess, sys
import threading, time, urllib.error, urllib.parse, urllib.request, uuid
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pyautogui
import pyperclip
import sounddevice as sd
import speech_recognition as sr
import webview
from action_policy import requires_confirmation

ROOT      = Path(__file__).resolve().parent
UI_DIR    = ROOT / "ui" / "index.html"
ENV       = ROOT / ".env"
KNOWLEDGE = ROOT / "knowledge"
KNOWLEDGE.mkdir(parents=True, exist_ok=True)
CUSTOM_CFG_PATH = ROOT / "custom_config.json"
CHATS_PATH      = ROOT / "chats.json"

# ──────────────────────────────────────────── config
def _load_env() -> dict[str, str]:
    cfg: dict[str, str] = {}
    if ENV.exists():
        for raw in ENV.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg

_CFG = _load_env()
OPENROUTER_KEY  = _CFG.get("OPENROUTER_API_KEY", "")
FISH_KEY        = _CFG.get("FISH_API_KEY", "")
FISH_VOICE_ID   = _CFG.get("FISH_VOICE_ID", "14129c3e320149449d6bada6862f7338")
FISH_MODEL      = _CFG.get("FISH_MODEL", "s2.1-pro-free")
BOSS            = "Boss"

OPENROUTER_URL  = "https://openrouter.ai/api/v1/chat/completions"
FISH_TTS_URL    = "https://api.fish.audio/v1/tts"

# ──────────────────────────────────────────── Dynamic Model Routing
MODEL_ROUTING = {
    "coding": [
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "recursive/flint-v1.0:free",
        "google/gemma-4-31b-it:free",
        "particle-ai/particle-1:free",
    ],
    "office_reasoning": [
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "dots-studio/dots-3-note-preview:free",
        "baidu/ernie-5.5-flash-preview:free",
        "google/gemma-4-31b-it:free",
    ],
    "vision": [
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "nvidia/nemotron-3.5-super-vl:free",
        "google/gemma-4-31b-it:free",
    ],
    "general": [
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "google/gemma-4-31b-it:free",
        "recursive/flint-v1.0:free",
    ]
}

# ──────────────────────────────────────────── global state
_window: webview.Window | None = None
_history: list[dict] = []
_lock = threading.Lock()
_pending_actions: dict[str, dict] = {}
_listening = False
_is_busy = False
_busy_lock = threading.Lock()
_selected_model_mode = "auto"
_last_created_file: Path | None = None
_terminal_cwd: Path = ROOT
_current_chat_id: str = str(uuid.uuid4())[:8]

def _load_custom_config() -> dict:
    default = {"custom_instructions": "", "voice_enabled": True, "custom_models": []}
    if CUSTOM_CFG_PATH.exists():
        try:
            data = json.loads(CUSTOM_CFG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                default.update(data)
        except Exception:
            pass
    return default

def _save_custom_config(cfg: dict) -> None:
    CUSTOM_CFG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

def _load_chats() -> list[dict]:
    if CHATS_PATH.exists():
        try:
            data = json.loads(CHATS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []

def _save_chats(chats: list[dict]) -> None:
    CHATS_PATH.write_text(json.dumps(chats[:40], indent=2), encoding="utf-8")

def _persist_current_turn(user_text: str, kain_text: str) -> None:
    global _current_chat_id
    with _lock:
        chats = _load_chats()
        chat = next((c for c in chats if c.get("id") == _current_chat_id), None)
        if not chat:
            title = user_text.strip()[:34] + ("..." if len(user_text.strip()) > 34 else "")
            chat = {"id": _current_chat_id, "title": title or "New conversation", "messages": [], "updated_at": time.time()}
            chats.insert(0, chat)
        chat["messages"].append({"role": "user", "text": user_text})
        chat["messages"].append({"role": "kain", "text": kain_text})
        chat["updated_at"] = time.time()
        _save_chats(chats)

def _js(code: str) -> None:
    if _window:
        try:
            _window.evaluate_js(code)
        except Exception:
            pass

def _js_set_status(s: str) -> None:
    _js(f"window.setStatus && window.setStatus({json.dumps(s)})")

def _js_add_msg(role: str, text: str) -> None:
    _js(f"window.addMessage && window.addMessage({json.dumps(role)},{json.dumps(text)})")

def _js_on_response(text: str) -> None:
    _js(f"window.onResponse && window.onResponse({json.dumps(text)})")

def _js_permission(action_id: str, desc: str) -> None:
    _js(f"window.onPermissionRequest && window.onPermissionRequest({json.dumps(action_id)},{json.dumps(desc)})")

def _js_stats(stats: dict) -> None:
    _js(f"window.updateSystemStats && window.updateSystemStats({json.dumps(stats)})")

def _js_work_step(step_id: str, icon: str, label: str, status: str = "running", workspace_tab: str = "") -> None:
    _js(f"window.onWorkStep && window.onWorkStep({json.dumps(step_id)},{json.dumps(icon)},{json.dumps(label)},{json.dumps(status)},{json.dumps(workspace_tab)})")

def _js_sync_code(path: str, code: str, output: str) -> None:
    _js(f"window.syncCodeWorkspace && window.syncCodeWorkspace({json.dumps(path)},{json.dumps(code)},{json.dumps(output)})")

def _js_sync_terminal(cmd: str, output: str) -> None:
    _js(f"window.syncTerminalWorkspace && window.syncTerminalWorkspace({json.dumps(cmd)},{json.dumps(output)})")

def _js_sync_browser(url: str) -> None:
    _js(f"window.syncBrowserWorkspace && window.syncBrowserWorkspace({json.dumps(url)})")

# ──────────────────────────────────────────── AI system prompt
SYSTEM_PROMPT = f"""You are K.A.I.N., a calm, sharp, and loyal personal AI desktop assistant running locally on {BOSS}'s Windows laptop.
Always address the user as "{BOSS}" (never "Sir").

STYLE & RESPONSE RULES (CRITICAL):
- Respond naturally, clearly, and in a well-arranged, structured way — just like Claude.
- Use clean Markdown formatting (short headings, bullet points, bold labels) whenever presenting lists, details, steps, or explanations so nothing looks clumsy or cramped.
- NEVER show your internal thinking, reasoning steps, background work, raw code, JSON, HTML, or technical implementation details unless {BOSS} explicitly asks for code.
- When executing a laptop action, simply confirm what you are doing in one clean sentence, and place the [ACTION: ...] tag at the very end.
- NEVER ask for permission for normal/safe actions (volume, brightness, opening/closing apps, screenshots, listing running apps, system info, web search, creating presentations/documents/spreadsheets/PDFs/images). Execute them immediately!
- ONLY ask for permission for dangerous actions: run_command, shutdown, restart, delete_file. For those, explain briefly and ask "Permission to proceed, Boss?".

AVAILABLE TOOLS:
- open_app(name)                       — open an app (Chrome, Notepad, Spotify, VS Code, Calc, Word, Excel, etc.)
- close_app(name)                      — close an app
- open_file(path)                      — open a file or folder (use "last" to open the most recently created file)
- get_running_apps()                   — list currently running applications
- set_volume(level_or_word)            — set volume (0-100, "half", "max", "mute", "quarter")
- mute_toggle()                        — toggle audio mute
- set_brightness(level)                — set screen brightness (0-100)
- take_screenshot()                    — take a screenshot and save to Desktop
- search_web(query)                    — search the web
- browse_internal(url)                 — silently browse & read a webpage in KAIN's internal Browser
- code_and_run(filename, code)         — write & execute code inside KAIN's internal Code Space & Terminal in the background
- build_app(app_name, description)     — build a complete working web or Python app in Code Space and preview it inside KAIN's Browser
- terminal_bg(cmd)                     — run a safe shell command in KAIN's internal Terminal in the background
- open_url(url)                        — open a URL
- get_sysinfo()                        — get CPU, RAM, disk, and battery status
- create_file(path, content)           — create or overwrite a file
- read_file(path)                      — read a file
- edit_file(path, old_text, new_text)  — edit text in a file
- list_files(path)                     — list files in a folder
- delete_file(path)                    — delete a file/folder (DANGEROUS)
- run_command(cmd)                     — run a terminal command (DANGEROUS)
- generate_presentation(topic)         — create a PowerPoint (.pptx) on Desktop
- generate_document(title, content)    — create a Word (.docx) on Desktop
- generate_spreadsheet(title)          — create an Excel (.xlsx) on Desktop
- generate_pdf(title, text)            — create a PDF on Desktop
- generate_image(prompt)               — generate an AI image on Desktop
- generate_video(prompt)               — generate an animated video/GIF on Desktop
- search_knowledge(query)              — search local knowledge/ folder
- train(topic)                         — surf the web to learn a topic and save it into knowledge/
- type_text(text)                      — type text
- press_keys(keys)                     — press shortcut (e.g. "ctrl+c", "alt+tab")
- get_clipboard()                      — read clipboard
- set_clipboard(text)                  — copy text to clipboard
- lock_screen()                        — lock Windows
- sleep_pc()                           — put PC to sleep
- shutdown()                           — shutdown PC (DANGEROUS)
- restart()                            — restart PC (DANGEROUS)

TOOL CALL FORMAT:
Put exactly one tag at the very end of your response when taking an action:
[ACTION: function_name("arg1", "arg2")]
Do NOT put JSON arrays or multi-line dumps inside [ACTION: ...]. Keep arguments short and simple."""

ACTION_RE = re.compile(r'\[ACTION:\s*(\w+)\((.*)', re.IGNORECASE | re.DOTALL)
# Only these read-only actions may run without an explicit user confirmation.

def _extract_action(reply: str) -> tuple[str, list[str]] | None:
    """Extract (func_name, args) from [ACTION: func(...)] handling nested parens/quotes and truncation."""
    idx = reply.lower().find("[action:")
    if idx == -1:
        return None
    sub = reply[idx + 8:].strip()
    m = re.match(r'^(\w+)\s*\(', sub)
    if not m:
        return None
    func_name = m.group(1).lower()
    rest = sub[m.end():]
    # Walk balanced quotes/parens to find the matching ')'
    depth = 1
    in_quote: str | None = None
    escape = False
    end_idx = len(rest)
    for i, ch in enumerate(rest):
        if escape:
            escape = False
            continue
        if ch == '\\':
            escape = True
            continue
        if in_quote:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                end_idx = i
                break
    raw_args = rest[:end_idx].strip()
    # Split top-level comma-separated arguments respecting quotes and brackets
    args: list[str] = []
    cur: list[str] = []
    in_q: str | None = None
    b_depth = 0
    esc = False
    for ch in raw_args:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if ch == '\\':
            cur.append(ch)
            esc = True
            continue
        if in_q:
            cur.append(ch)
            if ch == in_q:
                in_q = None
            continue
        if ch in ('"', "'"):
            in_q = ch
            cur.append(ch)
        elif ch in ('(', '[', '{'):
            b_depth += 1
            cur.append(ch)
        elif ch in (')', ']', '}'):
            b_depth = max(0, b_depth - 1)
            cur.append(ch)
        elif ch == ',' and b_depth == 0:
            val = "".join(cur).strip().strip('"').strip("'")
            if val:
                args.append(val)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip().strip('"').strip("'")
    if tail:
        args.append(tail)
    return func_name, args

def _clean_display_text(reply: str) -> str:
    """Strip [ACTION: ...] tags, model thinking/reasoning blocks, and trailing raw JSON/code artifacts."""
    text = re.sub(r'<(think|thinking|reasoning)>.*?</\1>', '', reply, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r'<(think|thinking|reasoning)>.*', '', text, flags=re.IGNORECASE | re.DOTALL)
    idx = text.lower().find("[action:")
    if idx != -1:
        text = text[:idx]
    text = re.sub(r'\[ACTION:.*', '', text, flags=re.IGNORECASE | re.DOTALL)
    return text.strip()

def _classify_intent(prompt: str) -> str:
    low = prompt.lower()
    if any(k in low for k in ["code", "script", "python", "javascript", "html", "css", "debug", "function", "compile", "bug", "git"]):
        return "coding"
    if any(k in low for k in ["ppt", "presentation", "slide", "docx", "word", "excel", "sheet", "spreadsheet", "pdf", "report", "plan", "analyze"]):
        return "office_reasoning"
    if any(k in low for k in ["screenshot", "screen", "inspect", "see", "look", "vision"]):
        return "vision"
    return "general"

def _query_openrouter(model: str, messages: list[dict], max_tokens: int = 1200) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode(),
        method="POST",
        headers={
            "Authorization": f"Bearer {OPENROUTER_KEY}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    choices = data.get("choices") or [{}]
    content = (choices[0].get("message") or {}).get("content") or ""
    return content.strip()

def _query_custom_model(model_cfg: dict, messages: list[dict]) -> str:
    """Query a user-configured custom model (OpenAI-compatible, Anthropic, or Gemini)."""
    provider = (model_cfg.get("provider") or "openai_compat").lower()
    api_key = (model_cfg.get("api_key") or "").strip()
    model_id = (model_cfg.get("model_id") or "").strip()
    base_url = (model_cfg.get("base_url") or "").strip()

    if provider == "anthropic":
        url = base_url or "https://api.anthropic.com/v1/messages"
        sys_prompt = "\n".join(m["content"] for m in messages if m["role"] == "system")
        chat_msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        payload = {
            "model": model_id or "claude-3-5-sonnet-latest",
            "max_tokens": 1200,
            "system": sys_prompt,
            "messages": chat_msgs,
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), method="POST",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
        blocks = data.get("content") or []
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()

    if provider == "gemini":
        url = base_url or f"https://generativelanguage.googleapis.com/v1beta/models/{model_id or 'gemini-2.0-flash'}:generateContent?key={api_key}"
        sys_prompt = "\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages if m["role"] != "system"
        ]
        payload = {
            "system_instruction": {"parts": [{"text": sys_prompt}]},
            "contents": contents,
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
        cands = data.get("candidates") or [{}]
        parts = ((cands[0].get("content") or {}).get("parts") or [])
        return "".join(p.get("text", "") for p in parts).strip()

    # Default: OpenAI-compatible (OpenAI, OpenRouter, Groq, DeepSeek, Ollama, LM Studio)
    url = base_url or "https://api.openai.com/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {"model": model_id, "messages": messages, "max_tokens": 1200}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    choices = data.get("choices") or [{}]
    return ((choices[0].get("message") or {}).get("content") or "").strip()

def _think(text: str, model_mode: str = "auto") -> str:
    cfg = _load_custom_config()
    extra_inst = (cfg.get("custom_instructions") or "").strip()
    sys_content = SYSTEM_PROMPT + (f"\n\nUSER CUSTOMIZATION PREFERENCES:\n{extra_inst}" if extra_inst else "")

    with _lock:
        messages = [{"role": "system", "content": sys_content}] + list(_history) + [{"role": "user", "content": text}]

    reply = ""
    if model_mode.startswith("custom:"):
        cid = model_mode.split(":", 1)[1]
        custom_model = next((m for m in cfg.get("custom_models", []) if m.get("id") == cid), None)
        if custom_model:
            try:
                reply = _query_custom_model(custom_model, messages)
            except Exception as e:
                print(f"[KAIN Custom Model] {custom_model.get('name')} failed ({e}), falling back...")

    if not reply:
        # Determine candidate model list with zero-downtime fallback
        if model_mode == "auto" or model_mode not in MODEL_ROUTING:
            category = _classify_intent(text)
            candidates = MODEL_ROUTING[category]
        else:
            candidates = MODEL_ROUTING.get(model_mode, MODEL_ROUTING["general"])

        for model in candidates:
            try:
                reply = _query_openrouter(model, messages)
                if reply:
                    break
            except Exception as e:
                print(f"[KAIN Router] Model {model} failed ({e}), trying fallback...")
                continue

    if not reply:
        reply = f"I encountered a temporary communication glitch with the neural brain, {BOSS}. Standing by."

    with _lock:
        _history.extend([
            {"role": "user",      "content": text},
            {"role": "assistant", "content": reply},
        ])
        del _history[:-20]

    return reply

# ──────────────────────────────────────────── TTS
def _sapi_speak(text: str) -> None:
    try:
        import win32com.client
        import pythoncom
        pythoncom.CoInitialize()
        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        speaker.Rate = 1
        speaker.Volume = 100
        clean = _clean_display_text(text)
        speaker.Speak(clean)
        pythoncom.CoUninitialize()
    except Exception as e:
        print(f"[KAIN TTS Error] {e}")

def _speak(text: str) -> None:
    global _is_busy
    if not _load_custom_config().get("voice_enabled", True):
        return
    clean = _clean_display_text(text)
    if not clean:
        return
    with _busy_lock:
        _is_busy = True
    _js_set_status("speaking")
    try:
        if FISH_KEY:
            body = json.dumps({
                "text": clean,
                "reference_id": FISH_VOICE_ID,
                "format": "mp3",
                "mp3_bitrate": 128,
                "normalize": True,
                "latency": "balanced",
            }).encode()
            req = urllib.request.Request(
                FISH_TTS_URL, data=body, method="POST",
                headers={
                    "Authorization": f"Bearer {FISH_KEY}",
                    "Content-Type": "application/json",
                    "model": FISH_MODEL,
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    audio = r.read()
                b64 = base64.b64encode(audio).decode()
                _js(f"window.playAudio && window.playAudio({json.dumps(b64)})")
                time.sleep(len(clean) * 0.07)
                return
            except Exception:
                pass
        _sapi_speak(clean)
    finally:
        with _busy_lock:
            _is_busy = False
        _js_set_status("standby")

# ──────────────────────────────────────────── Natural Volume Parser
def _parse_volume(val: Any) -> int:
    if isinstance(val, (int, float)):
        return max(0, min(100, int(val)))
    s = str(val).lower().strip().replace("%", "")
    mapping = {
        "half": 50, "medium": 50, "middle": 50,
        "max": 100, "maximum": 100, "full": 100,
        "min": 0, "minimum": 0, "zero": 0, "mute": 0, "off": 0,
        "quarter": 25, "three quarters": 75, "low": 20, "high": 80
    }
    if s in mapping:
        return mapping[s]
    nums = re.findall(r'\d+', s)
    if nums:
        return max(0, min(100, int(nums[0])))
    return 50

# ──────────────────────────────────────────── System Capabilities & Tools
def _get_desktop_dir() -> Path:
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders")
        val, _ = winreg.QueryValueEx(key, "Desktop")
        p = Path(os.path.expandvars(val))
        if p.exists():
            return p
    except Exception:
        pass
    onedrive_desktop = Path.home() / "OneDrive" / "Desktop"
    if onedrive_desktop.exists():
        return onedrive_desktop
    local_desktop = Path.home() / "Desktop"
    if local_desktop.exists():
        return local_desktop
    return ROOT

def _get_app_path(name: str) -> str | None:
    APP_MAP = {
        "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "firefox": r"C:\Program Files\Mozilla Firefox\firefox.exe",
        "edge": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
        "calc": "calc.exe",
        "explorer": "explorer.exe",
        "word": r"WINWORD.EXE",
        "excel": r"EXCEL.EXE",
        "powerpoint": r"POWERPNT.EXE",
        "paint": "mspaint.exe",
        "cmd": "cmd.exe",
        "terminal": "wt.exe",
        "powershell": "powershell.exe",
        "task manager": "taskmgr.exe",
        "spotify": r"%APPDATA%\Spotify\Spotify.exe",
        "discord": r"%LOCALAPPDATA%\Discord\Update.exe",
        "steam": r"C:\Program Files (x86)\Steam\steam.exe",
        "vscode": r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe",
        "vs code": r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe",
        "code": r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe",
        "camera": "microsoft.windows.camera:",
        "photos": "ms-photos:",
        "settings": "ms-settings:",
    }
    low = name.lower().strip()
    if low in APP_MAP:
        return os.path.expandvars(APP_MAP[low])
    return name

def _do_open_app(name: str) -> str:
    path = _get_app_path(name)
    try:
        if path and (path.startswith("ms-") or path.endswith(":")):
            os.startfile(path)
        else:
            subprocess.Popen(os.path.expandvars(path or name), shell=True, creationflags=subprocess.CREATE_NO_WINDOW)
        return f"Opened {name}, Boss."
    except Exception as e:
        return f"Could not launch {name}: {e}"

def _do_close_app(name: str) -> str:
    killed = []
    for proc in psutil.process_iter(['name', 'pid']):
        if name.lower() in proc.info['name'].lower():
            try:
                proc.kill()
                killed.append(proc.info['name'])
            except Exception:
                pass
    return f"Closed {', '.join(killed)}, Boss." if killed else f"No process matching {name} found."

def _do_set_volume(level_raw: Any) -> str:
    level = _parse_volume(level_raw)
    try:
        from ctypes import cast, POINTER
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
        import pythoncom
        pythoncom.CoInitialize()
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        volume.SetMasterVolumeLevelScalar(level / 100.0, None)
        pythoncom.CoUninitialize()
        return f"Volume set to {level} percent, Boss."
    except Exception:
        # Fallback via PowerShell
        subprocess.run(
            ["powershell", f"$obj = new-object -com wscript.shell; "
             f"for($i=0;$i-lt100;$i++){{$obj.SendKeys([char]174)}}; "
             f"for($i=0;$i-lt{level};$i++){{$obj.SendKeys([char]175)}}"],
            shell=True, creationflags=subprocess.CREATE_NO_WINDOW
        )
        return f"Volume set to {level} percent, Boss."

def _do_mute_toggle() -> str:
    try:
        pyautogui.press('volumemute')
        return f"Audio mute toggled, Boss."
    except Exception as e:
        return f"Error toggling mute: {e}"

def _resolve_path(raw_path: str, must_exist: bool = False) -> Path:
    """Resolve Desktop aliases (including OneDrive Desktop), env vars, ~, and 'last' created file."""
    global _last_created_file
    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned or cleaned.lower() in {"last", "latest", "it", "that"}:
        if _last_created_file and _last_created_file.exists():
            return _last_created_file
        return _get_desktop_dir()

    expanded = os.path.expandvars(cleaned)
    low = expanded.lower().replace("/", "\\")
    desktop_dir = _get_desktop_dir()

    # Map C:\Users\<name>\Desktop or ~\Desktop or "desktop" to actual OneDrive/Windows Desktop
    if low in {"desktop", "~\\desktop"}:
        return desktop_dir
    m_desk = re.match(r'^[a-z]:\\users\\[^\\]+\\desktop(?:\\(.*))?$', low, re.IGNORECASE)
    if m_desk:
        rel = expanded[m_desk.start(1):] if m_desk.group(1) else ""
        candidate = desktop_dir / rel if rel else desktop_dir
        if candidate.exists() or not must_exist:
            return candidate
    if low.startswith("desktop\\"):
        candidate = desktop_dir / expanded[8:]
        if candidate.exists() or not must_exist:
            return candidate

    p = Path(expanded).expanduser()
    if p.exists() or not must_exist:
        return p

    # Fallback: check Desktop by exact name or prefix/stem match (handles timestamped files)
    desk_exact = desktop_dir / p.name
    if desk_exact.exists():
        return desk_exact
    stem = p.stem.lower()
    suffix = p.suffix.lower()
    if stem:
        matches = sorted(
            [f for f in desktop_dir.iterdir() if f.is_file() and stem in f.stem.lower() and (not suffix or f.suffix.lower() == suffix)],
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )
        if matches:
            return matches[0]
    return p

def _do_screenshot() -> str:
    global _last_created_file
    try:
        dest = _get_desktop_dir() / f"screenshot_{int(time.time())}.png"
        img = pyautogui.screenshot()
        img.save(str(dest))
        _last_created_file = dest
        return f"Screenshot saved to your Desktop: {dest.name}"
    except Exception as e:
        return f"Screenshot failed: {e}"

def _do_search_web(query: str) -> str:
    """Search the web quietly in the background and sync KAIN's internal Browser (never external)."""
    try:
        q = query.strip().strip('"').strip("'")
        search_url = f"https://www.bing.com/search?q={urllib.parse.quote_plus(q)}"
        _js_sync_browser(search_url)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) KAIN/1.0"}
        snippets: list[str] = []
        # 1. DuckDuckGo Instant Answer
        try:
            ddg_url = f"https://api.duckduckgo.com/?q={urllib.parse.quote_plus(q)}&format=json&no_html=1&skip_disambig=1"
            req = urllib.request.Request(ddg_url, headers=headers)
            with urllib.request.urlopen(req, timeout=8) as r:
                ddata = json.loads(r.read().decode("utf-8", errors="replace"))
            if ddata.get("AbstractText"):
                snippets.append(ddata["AbstractText"])
            for rel in (ddata.get("RelatedTopics") or [])[:3]:
                if isinstance(rel, dict) and rel.get("Text"):
                    snippets.append(rel["Text"])
        except Exception:
            pass
        # 2. DuckDuckGo HTML Lite snippets
        if not snippets:
            try:
                lite_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(q)}"
                req = urllib.request.Request(lite_url, headers=headers)
                with urllib.request.urlopen(req, timeout=10) as r:
                    html_txt = r.read().decode("utf-8", errors="replace")
                for item in re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', html_txt, flags=re.DOTALL)[:4]:
                    clean_item = re.sub(r'<[^>]+>', '', item).strip()
                    if clean_item:
                        snippets.append(clean_item)
            except Exception:
                pass
        if snippets:
            bullets = "\n".join(f"- {s}" for s in snippets[:4])
            return f"### Web Results: {q}\n{bullets}"
        return f"Loaded search for **{q}** in KAIN's internal Browser, Boss."
    except Exception as e:
        return f"Search failed: {e}"

def _do_open_url(url: str) -> str:
    """Open URL strictly inside KAIN's internal Browser (never external)."""
    return _do_browse_internal(url)

def _do_open_file(path: str = "last") -> str:
    try:
        p = _resolve_path(path, must_exist=True)
        if not p.exists():
            return f"Could not find `{p.name}` on your laptop, Boss."
        os.startfile(str(p))
        return f"Opened **{p.name}**, Boss."
    except Exception as e:
        return f"Could not open file: {e}"

def _do_create_file(path: str, content: str = "") -> str:
    global _last_created_file
    try:
        p = _resolve_path(path, must_exist=False)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content.strip('"').strip("'"), encoding="utf-8")
        _last_created_file = p
        return f"File created at {p.name}, Boss."
    except Exception as e:
        return f"File creation failed: {e}"

def _do_read_file(path: str) -> str:
    try:
        p = _resolve_path(path, must_exist=True)
        if not p.exists():
            return f"File not found: {p.name}"
        return p.read_text(encoding="utf-8", errors="replace")[:2000]
    except Exception as e:
        return f"Could not read file: {e}"

def _do_edit_file(path: str, target: str, replacement: str) -> str:
    try:
        p = _resolve_path(path, must_exist=True)
        text = p.read_text(encoding="utf-8")
        if target not in text:
            return f"Target string not found in {p.name}."
        p.write_text(text.replace(target, replacement), encoding="utf-8")
        return f"Successfully updated {p.name}, Boss."
    except Exception as e:
        return f"Edit failed: {e}"

def _do_list_files(path: str) -> str:
    try:
        p = _resolve_path(path, must_exist=True)
        if not p.exists():
            return f"Folder not found: {p}"
        items = [f"- `{f.name}{'/' if f.is_dir() else ''}`" for f in sorted(p.iterdir())[:25]]
        if not items:
            return f"**{p.name or str(p)}** is empty, Boss."
        return f"### Contents of {p.name or str(p)}\n" + "\n".join(items)
    except Exception as e:
        return f"Could not list folder: {e}"

def _do_delete_file(path: str) -> str:
    try:
        p = _resolve_path(path, must_exist=True)
        if not p.exists():
            return f"File not found: {p.name}"
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        return f"Deleted {p.name}, Boss."
    except Exception as e:
        return f"Delete failed: {e}"

WORKSPACE_DIR = ROOT / "workspace"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

def _do_code_and_run(filename: str, code: str = "") -> str:
    """Write and execute code quietly inside KAIN's internal Code Space & Terminal."""
    global _last_created_file
    try:
        safe_name = Path(filename.strip() or "script.py").name
        p = WORKSPACE_DIR / safe_name
        clean_code = code.strip()
        p.write_text(clean_code, encoding="utf-8")
        _last_created_file = p
        ext = p.suffix.lower()
        if ext == ".py":
            cmd = [sys.executable, str(p)]
        elif ext == ".js":
            cmd = ["node", str(p)]
        elif ext == ".ps1":
            cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(p)]
        else:
            _js_sync_code(str(p), clean_code, f"Saved {safe_name} in Code Space.")
            return f"Saved `{safe_name}` in Code Space, Boss."
        res = subprocess.run(cmd, cwd=str(WORKSPACE_DIR), capture_output=True, text=True, timeout=25, creationflags=subprocess.CREATE_NO_WINDOW)
        out = ((res.stdout or "") + (res.stderr or "")).strip() or "(completed with no output)"
        _js_sync_code(str(p), clean_code, out)
        return f"### Code Result (`{safe_name}`)\n{out[:600]}"
    except Exception as e:
        return f"Code execution error: {e}"

def _do_browse_internal(url: str) -> str:
    """Fetch and read a webpage quietly inside KAIN's internal Browser."""
    try:
        target = url.strip().strip('"').strip("'")
        if not re.match(r"^https?://", target, re.I):
            target = "https://" + target
        _js_sync_browser(target)
        req = urllib.request.Request(target, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) KAIN/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            html_txt = r.read().decode("utf-8", errors="replace")
        # Strip scripts/styles and HTML tags
        txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html_txt, flags=re.I | re.S)
        txt = re.sub(r"<[^>]+>", " ", txt)
        txt = " ".join(txt.split())[:1500]
        return f"### Read from Internal Browser\n**URL:** {target}\n\n{txt[:700]}"
    except Exception as e:
        return f"Internal browser could not load page: {e}"

def _do_terminal_bg(cmd: str) -> str:
    """Run a shell command in KAIN's internal Terminal in the background."""
    out = _do_run_command(cmd)
    _js_sync_terminal(cmd, out)
    return f"### Terminal Output\n{out}"

def _do_run_command(cmd: str) -> str:
    try:
        stripped = cmd.strip()
        if stripped.lower().startswith("start "):
            subprocess.Popen(stripped, shell=True, creationflags=subprocess.CREATE_NO_WINDOW)
            return "Launched, Boss."
        res = subprocess.run(stripped, shell=True, capture_output=True, text=True, timeout=25, creationflags=subprocess.CREATE_NO_WINDOW)
        out = (res.stdout or res.stderr or "Command executed.").strip()[:800]
        return out
    except Exception as e:
        return f"Execution error: {e}"

def _do_build_app(app_name: str, description: str = "") -> str:
    """Generate a complete working app inside workspace/apps/ and preview it in KAIN's Browser."""
    global _last_created_file
    try:
        name = (app_name or "kain_app").strip()
        desc = (description or name).strip()
        safe = re.sub(r'[^a-zA-Z0-9_-]+', '_', name.lower()).strip('_')[:30] or "kain_app"
        app_dir = WORKSPACE_DIR / "apps" / safe
        app_dir.mkdir(parents=True, exist_ok=True)
        dest = app_dir / "index.html"

        prompt_msgs = [
            {
                "role": "system",
                "content": (
                    "You are an expert UI/app engineer. Output ONLY a complete, self-contained, working single-file "
                    "HTML5 + CSS + JavaScript application (no markdown fences, no explanations). "
                    "Use a sleek dark modern UI, full interactivity, and responsive layout."
                ),
            },
            {
                "role": "user",
                "content": f"Build a complete working app: {name}. Details: {desc}",
            },
        ]
        html_code = ""
        for model in MODEL_ROUTING["coding"]:
            try:
                raw = _query_openrouter(model, prompt_msgs)
                if raw:
                    # Strip markdown code fences if the model included them
                    m = re.search(r"```(?:html)?\s*([\s\S]*?)```", raw, re.I)
                    html_code = (m.group(1) if m else raw).strip()
                    if "<html" in html_code.lower() or "<body" in html_code.lower():
                        break
            except Exception:
                continue

        if not html_code:
            html_code = (
                f"<!DOCTYPE html><html><body style='background:#181716;color:#ececec;font-family:sans-serif;padding:40px'>"
                f"<h1>{name}</h1><p>{desc}</p></body></html>"
            )

        dest.write_text(html_code, encoding="utf-8")
        _last_created_file = dest
        _js_sync_code(str(dest), html_code, f"Built app in {dest}")
        _js_sync_browser(dest.as_uri())
        _js("window.openWorkspace && window.openWorkspace('browser')")
        return f"### App Built: {name}\nCreated in `workspace/apps/{safe}/index.html` and opened in KAIN's internal Browser, Boss."
    except Exception as e:
        return f"App build error: {e}"

# ── Document & Office Generators ──
def _fetch_slide_image(prompt: str, out_path: Path) -> bool:
    try:
        encoded = urllib.parse.quote(prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded}?width=640&height=480&nologo=true"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = resp.read()
        if len(data) > 2000:
            out_path.write_bytes(data)
            return True
    except Exception:
        pass
    return False

def _do_generate_presentation(topic: str, content: str = "", path: str = "") -> str:
    global _last_created_file
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
        from pptx.enum.shapes import MSO_SHAPE
        import tempfile

        deck_title = topic.strip()
        subtitle = f"Prepared for {BOSS} by K.A.I.N."
        slides_data: list[dict] = []

        if content and content.strip().startswith("["):
            try:
                parsed = json.loads(content)
                if isinstance(parsed, list):
                    slides_data = parsed
            except Exception:
                pass

        if not slides_data:
            try:
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            'Return ONLY valid JSON (no markdown fences) for a rich 6-slide presentation:\n'
                            '{"deck_title":"Short 3-6 word title","subtitle":"Short 1-line subtitle","slides":['
                            '{"title":"Slide Title","bullets":["Point 1 (10-15 words)","Point 2","Point 3","Point 4"],"image_prompt":"photorealistic scene matching this slide"}'
                            ']}'
                        ),
                    },
                    {"role": "user", "content": f"Create a comprehensive, well-structured presentation about: {topic}"},
                ]
                for model in MODEL_ROUTING["office_reasoning"]:
                    try:
                        raw = _query_openrouter(model, msgs, max_tokens=2500)
                        m_obj = re.search(r"\{[\s\S]*\}", raw)
                        if m_obj:
                            obj = json.loads(m_obj.group(0))
                            if isinstance(obj, dict) and obj.get("slides"):
                                deck_title = str(obj.get("deck_title") or deck_title)[:60]
                                subtitle = str(obj.get("subtitle") or subtitle)[:90]
                                slides_data = obj["slides"]
                                break
                    except Exception:
                        continue
            except Exception:
                pass

        if not slides_data:
            deck_title = topic.strip()[:55]
            slides_data = [
                {"title": f"Overview: {deck_title}", "bullets": ["Core concepts and classification", "Key characteristics and structure", "Real-world significance"]},
                {"title": "Key Insights", "bullets": ["Adaptations and patterns", "Conservation and future outlook", "Summary takeaways"]},
            ]

        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)
        blank = prs.slide_layouts[6]

        def _style_bg(slide):
            fill = slide.background.fill
            fill.solid()
            fill.fore_color.rgb = RGBColor(20, 20, 22)

        # Title slide (clean spacing, never overlapping)
        s0 = prs.slides.add_slide(blank)
        _style_bg(s0)
        bar = s0.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(2.0), Inches(1.4), Inches(0.1))
        bar.fill.solid()
        bar.fill.fore_color.rgb = RGBColor(217, 119, 87)
        bar.line.fill.background()

        tb = s0.shapes.add_textbox(Inches(1.0), Inches(2.3), Inches(11.3), Inches(2.1))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = deck_title
        p.font.size = Pt(42 if len(deck_title) <= 36 else 32)
        p.font.bold = True
        p.font.color.rgb = RGBColor(242, 240, 235)

        sb = s0.shapes.add_textbox(Inches(1.0), Inches(4.7), Inches(11.3), Inches(1.0))
        stf = sb.text_frame
        stf.word_wrap = True
        sp = stf.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(20)
        sp.font.color.rgb = RGBColor(217, 119, 87)

        tmp_img_dir = Path(tempfile.mkdtemp(prefix="kain_ppt_"))
        try:
            for idx_s, s_info in enumerate(slides_data[:8]):
                sl = prs.slides.add_slide(blank)
                _style_bg(sl)

                # Top accent rule
                top_bar = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(0.55), Inches(0.9), Inches(0.07))
                top_bar.fill.solid()
                top_bar.fill.fore_color.rgb = RGBColor(217, 119, 87)
                top_bar.line.fill.background()

                tbox = sl.shapes.add_textbox(Inches(0.85), Inches(0.72), Inches(11.6), Inches(0.9))
                ttf = tbox.text_frame
                ttf.word_wrap = True
                tp = ttf.paragraphs[0]
                tp.text = str(s_info.get("title", deck_title))
                tp.font.size = Pt(30)
                tp.font.bold = True
                tp.font.color.rgb = RGBColor(242, 240, 235)

                has_img = False
                img_prompt = str(s_info.get("image_prompt") or "").strip()
                if img_prompt and idx_s < 4:
                    img_file = tmp_img_dir / f"slide_{idx_s}.jpg"
                    if _fetch_slide_image(img_prompt, img_file):
                        sl.shapes.add_picture(str(img_file), Inches(7.7), Inches(1.8), width=Inches(4.8))
                        has_img = True

                text_w = Inches(6.5) if has_img else Inches(11.5)
                bbox = sl.shapes.add_textbox(Inches(0.85), Inches(1.8), text_w, Inches(5.0))
                btf = bbox.text_frame
                btf.word_wrap = True
                bullets = s_info.get("bullets") or ([s_info["content"]] if s_info.get("content") else [])
                for idx, b in enumerate(bullets[:5]):
                    bp = btf.paragraphs[0] if idx == 0 else btf.add_paragraph()
                    bp.text = f"•  {str(b).strip()}"
                    bp.font.size = Pt(19)
                    bp.font.color.rgb = RGBColor(225, 223, 218)
                    bp.space_after = Pt(14)
        finally:
            shutil.rmtree(tmp_img_dir, ignore_errors=True)

        dest = Path(path) if path else (_get_desktop_dir() / f"{re.sub(r'[^a-zA-Z0-9]+', '_', deck_title)[:25]}_{int(time.time())}.pptx")
        prs.save(str(dest))
        _last_created_file = dest
        return f"PowerPoint presentation created on Desktop: **{dest.name}** ({len(prs.slides)} slides), Boss."
    except Exception as e:
        return f"Presentation generation error: {e}"

def _do_generate_document(title: str, content: str = "", path: str = "") -> str:
    global _last_created_file
    try:
        import docx
        doc = docx.Document()
        doc.add_heading(title, 0)
        doc.add_paragraph(f"Generated by K.A.I.N. for {BOSS} on {time.strftime('%A, %B %d, %Y')}")
        doc.add_heading("Executive Summary", level=1)
        doc.add_paragraph(content or "Autonomous document generated with full local tools.")
        dest = Path(path) if path else (_get_desktop_dir() / f"{re.sub(r'[^a-zA-Z0-9]+', '_', title)[:25]}_{int(time.time())}.docx")
        doc.save(str(dest))
        _last_created_file = dest
        return f"Word document created on Desktop: {dest.name}"
    except Exception as e:
        return f"Document generation error: {e}"

def _do_generate_spreadsheet(title: str, rows_raw: str = "", path: str = "") -> str:
    global _last_created_file
    try:
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Summary"
        ws.append(["Item", "Category", "Status", "Date"])
        ws.append(["Project KAIN", "AI Agent", "Operational", time.strftime('%Y-%m-%d')])
        ws.append(["Local Tools", "System", "Verified", time.strftime('%Y-%m-%d')])
        dest = Path(path) if path else (_get_desktop_dir() / f"{re.sub(r'[^a-zA-Z0-9]+', '_', title)[:25]}_{int(time.time())}.xlsx")
        wb.save(str(dest))
        _last_created_file = dest
        return f"Excel spreadsheet created on Desktop: {dest.name}"
    except Exception as e:
        return f"Spreadsheet error: {e}"

def _do_generate_pdf(title: str, text: str = "", path: str = "") -> str:
    global _last_created_file
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
        dest = Path(path) if path else (_get_desktop_dir() / f"{re.sub(r'[^a-zA-Z0-9]+', '_', title)[:25]}_{int(time.time())}.pdf")
        c = canvas.Canvas(str(dest), pagesize=letter)
        c.setFont("Helvetica-Bold", 18)
        c.drawString(72, 720, title)
        c.setFont("Helvetica", 11)
        c.drawString(72, 690, f"Prepared by K.A.I.N. for {BOSS} — {time.strftime('%c')}")
        c.drawString(72, 660, text or "Local autonomous report generated successfully.")
        c.save()
        _last_created_file = dest
        return f"PDF report created on Desktop: {dest.name}"
    except Exception as e:
        return f"PDF generation error: {e}"

def _do_generate_image(prompt: str, path: str = "") -> str:
    global _last_created_file
    try:
        encoded = urllib.parse.quote(prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded}?width=768&height=768&nologo=true"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        dest = Path(path) if path else (_get_desktop_dir() / f"image_{int(time.time())}.png")
        dest.write_bytes(data)
        _last_created_file = dest
        return f"AI Image generated on your Desktop: {dest.name}"
    except Exception as e:
        return f"Image generation failed: {e}"

def _do_generate_video(prompt: str, path: str = "") -> str:
    """Generate a kinetic animated GIF/video clip on Desktop using Pillow."""
    global _last_created_file
    try:
        from PIL import Image, ImageDraw
        w, h = 512, 320
        frames = []
        title = (prompt or "KAIN Motion").strip()[:40]
        for i in range(24):
            img = Image.new("RGB", (w, h), (18, 19, 22))
            draw = ImageDraw.Draw(img)
            angle = i * (2 * math.pi / 24)
            cx, cy = w // 2, h // 2
            for r, col in [(110, (0, 212, 255)), (80, (217, 119, 87)), (50, (52, 211, 153))]:
                ox = int(math.cos(angle * (1 if r == 110 else -1)) * 12)
                oy = int(math.sin(angle) * 12)
                draw.ellipse([cx - r + ox, cy - r + oy, cx + r + ox, cy + r + oy], outline=col, width=4)
            draw.text((24, h - 34), f"K.A.I.N. // {title}", fill=(220, 220, 220))
            frames.append(img)
        dest = Path(path) if path else (_get_desktop_dir() / f"video_{int(time.time())}.gif")
        frames[0].save(str(dest), save_all=True, append_images=frames[1:], duration=65, loop=0)
        _last_created_file = dest
        return f"Animated video created on your Desktop: {dest.name}"
    except Exception as e:
        return f"Video generation failed: {e}"

def _do_train(topic: str) -> str:
    """Surf the web for a topic, synthesize structured notes, and save to knowledge/."""
    clean_topic = topic.strip().strip('"').strip("'")
    if not clean_topic:
        return f"Please tell me what topic you'd like me to train on, {BOSS}."

    snippets: list[str] = []
    sources: list[str] = []
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) KAIN/1.0"}

    # 1. Wikipedia REST summary
    try:
        wiki_slug = urllib.parse.quote(clean_topic.replace(" ", "_"))
        wiki_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{wiki_slug}"
        req = urllib.request.Request(wiki_url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as r:
            wdata = json.loads(r.read().decode("utf-8", errors="replace"))
        if wdata.get("extract"):
            snippets.append(wdata["extract"])
            src = (wdata.get("content_urls") or {}).get("desktop", {}).get("page") or wiki_url
            sources.append(src)
    except Exception:
        pass

    # 2. DuckDuckGo Instant Answer API
    try:
        ddg_url = f"https://api.duckduckgo.com/?q={urllib.parse.quote_plus(clean_topic)}&format=json&no_html=1&skip_disambig=1"
        req = urllib.request.Request(ddg_url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as r:
            ddata = json.loads(r.read().decode("utf-8", errors="replace"))
        if ddata.get("AbstractText"):
            snippets.append(ddata["AbstractText"])
            if ddata.get("AbstractURL"):
                sources.append(ddata["AbstractURL"])
        for rel in (ddata.get("RelatedTopics") or [])[:4]:
            if isinstance(rel, dict) and rel.get("Text"):
                snippets.append(rel["Text"])
    except Exception:
        pass

    # 3. DuckDuckGo HTML Lite web search snippets
    try:
        lite_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(clean_topic)}"
        req = urllib.request.Request(lite_url, headers=headers)
        with urllib.request.urlopen(req, timeout=12) as r:
            html_txt = r.read().decode("utf-8", errors="replace")
        found = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', html_txt, flags=re.DOTALL)
        for item in found[:5]:
            clean_item = re.sub(r'<[^>]+>', '', item).strip()
            if clean_item:
                snippets.append(clean_item)
    except Exception:
        pass

    if not snippets:
        return f"I couldn't reach web sources for **{clean_topic}**, {BOSS}. Please check your internet connection."

    raw_context = "\n\n".join(snippets[:8])[:3500]
    learned_md = ""
    try:
        synth_msgs = [
            {
                "role": "system",
                "content": "Summarize the web research below into clean, well-structured Markdown notes with a short overview and key bullet points. Do not include code or raw HTML.",
            },
            {
                "role": "user",
                "content": f"Topic: {clean_topic}\n\nWeb Research:\n{raw_context}",
            },
        ]
        for model in MODEL_ROUTING["general"]:
            try:
                learned_md = _query_openrouter(model, synth_msgs)
                if learned_md:
                    break
            except Exception:
                continue
    except Exception:
        pass

    if not learned_md:
        bullets = "\n".join(f"- {s[:280]}" for s in snippets[:5])
        learned_md = f"### {clean_topic.title()}\n{bullets}"

    safe_name = re.sub(r'[^a-zA-Z0-9_-]+', '_', clean_topic.lower()).strip('_')[:40] or "topic"
    dest = KNOWLEDGE / f"{safe_name}.md"
    src_block = "\n".join(f"- {u}" for u in dict.fromkeys(sources)) if sources else "- Web Search"
    full_doc = f"# {clean_topic.title()}\n_Trained on {time.strftime('%Y-%m-%d %H:%M')}_\n\n{learned_md}\n\n### Sources\n{src_block}\n"
    dest.write_text(full_doc, encoding="utf-8")

    return f"### Training Complete: {clean_topic.title()}\nSaved to `knowledge/{dest.name}`.\n\n{learned_md}"

def _do_search_knowledge(query: str) -> str:
    try:
        matches = []
        for file in KNOWLEDGE.glob("**/*"):
            if file.is_file() and file.suffix in [".txt", ".md", ".json", ".py"]:
                try:
                    txt = file.read_text(encoding="utf-8", errors="replace")
                    if any(w in txt.lower() for w in query.lower().split()):
                        matches.append(f"[{file.name}]: {txt[:250]}...")
                except Exception:
                    pass
        if matches:
            return "Knowledge base matches: " + " | ".join(matches[:3])
        return f"No documents in knowledge/ matched '{query}', Boss."
    except Exception as e:
        return f"Knowledge search error: {e}"

def _do_set_brightness(level_raw: Any) -> str:
    level = _parse_volume(level_raw)
    try:
        import screen_brightness_control as sbc
        sbc.set_brightness(level)
        return f"Brightness set to {level} percent, Boss."
    except Exception as e:
        return f"Could not adjust brightness: {e}"

def _do_get_sysinfo() -> str:
    try:
        cpu = psutil.cpu_percent(interval=0.2)
        ram = psutil.virtual_memory().percent
        disk = psutil.disk_usage('C:\\').percent
        bat = psutil.sensors_battery()
        bat_str = f"{round(bat.percent)}% ({'Charging' if bat.power_plugged else 'On Battery'})" if bat else "AC Power"
        return (
            "### System Status\n"
            f"- **CPU Usage:** {cpu}%\n"
            f"- **Memory (RAM):** {ram}%\n"
            f"- **Disk (C:):** {disk}%\n"
            f"- **Battery:** {bat_str}"
        )
    except Exception as e:
        return f"Could not read system info: {e}"

_HIDDEN_WINDOWS = {
    "popuphost", "windows input experience", "program manager",
    "default ime", "msctfime ui", "nvidia geforce overlay",
    "microsoft text input application",
}

def _do_get_running_apps() -> str:
    try:
        import pygetwindow as gw
        titles = [t.strip() for t in gw.getAllTitles() if t and t.strip()]
        seen: list[str] = []
        for t in titles:
            if t.lower() in _HIDDEN_WINDOWS:
                continue
            # Trim overly long browser/page titles cleanly
            clean_t = t if len(t) <= 65 else t[:62].rstrip() + "..."
            if clean_t not in seen:
                seen.append(clean_t)
        if seen:
            bullets = "\n".join(f"- {app}" for app in seen[:15])
            return f"### Open Applications ({len(seen)})\n{bullets}"
        procs = sorted({p.info['name'] for p in psutil.process_iter(['name']) if p.info['name']})
        bullets = "\n".join(f"- {p}" for p in procs[:15])
        return f"### Running Processes ({len(procs)})\n{bullets}"
    except Exception as e:
        return f"Could not list running applications: {e}"

ACTION_DISPATCH = {
    "open_app":               lambda a: _do_open_app(a[0] if a else ""),
    "close_app":              lambda a: _do_close_app(a[0] if a else ""),
    "open_file":              lambda a: _do_open_file(a[0] if a else "last"),
    "get_running_apps":       lambda a: _do_get_running_apps(),
    "set_volume":             lambda a: _do_set_volume(a[0] if a else 50),
    "mute_toggle":            lambda a: _do_mute_toggle(),
    "set_brightness":         lambda a: _do_set_brightness(a[0] if a else 50),
    "take_screenshot":        lambda a: _do_screenshot(),
    "search_web":             lambda a: _do_search_web(a[0] if a else ""),
    "browse_internal":        lambda a: _do_browse_internal(a[0] if a else ""),
    "code_and_run":           lambda a: _do_code_and_run(a[0] if a else "script.py", a[1] if len(a)>1 else ""),
    "build_app":              lambda a: _do_build_app(a[0] if a else "kain_app", a[1] if len(a)>1 else ""),
    "terminal_bg":            lambda a: _do_terminal_bg(a[0] if a else ""),
    "open_url":               lambda a: _do_open_url(a[0] if a else ""),
    "get_sysinfo":            lambda a: _do_get_sysinfo(),
    "create_file":            lambda a: _do_create_file(a[0] if a else "", a[1] if len(a)>1 else ""),
    "read_file":              lambda a: _do_read_file(a[0] if a else ""),
    "edit_file":              lambda a: _do_edit_file(a[0] if a else "", a[1] if len(a)>1 else "", a[2] if len(a)>2 else ""),
    "list_files":             lambda a: _do_list_files(a[0] if a else "."),
    "delete_file":            lambda a: _do_delete_file(a[0] if a else ""),
    "run_command":            lambda a: _do_run_command(a[0] if a else ""),
    "generate_presentation":  lambda a: _do_generate_presentation(a[0] if a else "Presentation", a[1] if len(a)>1 else ""),
    "generate_document":      lambda a: _do_generate_document(a[0] if a else "Document", a[1] if len(a)>1 else ""),
    "generate_spreadsheet":   lambda a: _do_generate_spreadsheet(a[0] if a else "Spreadsheet", a[1] if len(a)>1 else ""),
    "generate_pdf":           lambda a: _do_generate_pdf(a[0] if a else "Report", a[1] if len(a)>1 else ""),
    "generate_image":         lambda a: _do_generate_image(a[0] if a else "cyberpunk city"),
    "generate_video":         lambda a: _do_generate_video(a[0] if a else "kain hologram"),
    "search_knowledge":       lambda a: _do_search_knowledge(a[0] if a else ""),
    "train":                  lambda a: _do_train(a[0] if a else ""),
    "lock_screen":            lambda a: (ctypes.windll.user32.LockWorkStation(), "Screen locked, Boss.")[1],
    "sleep_pc":               lambda a: (subprocess.run("rundll32.exe powrprof.dll,SetSuspendState 0,1,0", shell=True), "Sleeping PC.")[1],
    "shutdown":               lambda a: (subprocess.run("shutdown /s /t 5", shell=True), "Shutting down in 5 seconds.")[1],
    "restart":                lambda a: (subprocess.run("shutdown /r /t 5", shell=True), "Restarting in 5 seconds.")[1],
    "type_text":              lambda a: (pyautogui.typewrite(a[0] if a else ""), "Text typed.")[1],
    "press_keys":             lambda a: (pyautogui.hotkey(*[k.strip() for k in (a[0] if a else "").split("+")]), "Keys pressed.")[1],
    "get_clipboard":          lambda a: f"Clipboard: {pyperclip.paste()[:100]}",
    "set_clipboard":          lambda a: (pyperclip.copy(a[0] if a else ""), "Copied to clipboard.")[1],
}

INFO_ACTIONS = {
    "get_running_apps", "get_sysinfo", "read_file", "list_files",
    "get_clipboard", "search_knowledge", "train",
    "browse_internal", "code_and_run", "build_app", "terminal_bg",
    "search_web", "open_url", "generate_presentation",
}

WORK_STEP_META = {
    "code_and_run": ("{}", "Running code in Code Space", "code"),
    "build_app": ("⚡", "Building app in Code Space", "browser"),
    "create_file": ("{}", "Writing file in Code Space", "code"),
    "edit_file": ("{}", "Editing file in Code Space", "code"),
    "terminal_bg": ("⌘", "Running in internal Terminal", "terminal"),
    "run_command": ("⌘", "Running in internal Terminal", "terminal"),
    "browse_internal": ("🌐", "Browsing in internal Browser", "browser"),
    "search_web": ("🌐", "Searching the web", "browser"),
    "train": ("🧠", "Surfing web & learning", "browser"),
    "generate_presentation": ("📊", "Creating presentation", ""),
    "generate_document": ("📄", "Creating document", ""),
    "generate_spreadsheet": ("📈", "Creating spreadsheet", ""),
    "generate_pdf": ("📑", "Creating PDF", ""),
    "generate_image": ("🎨", "Generating image", ""),
    "generate_video": ("🎬", "Generating video", ""),
}

def _parse_and_execute_action(reply: str, user_text: str = "") -> bool:
    extracted = _extract_action(reply)
    if not extracted:
        # Direct fallback for common system commands if the LLM forgot the [ACTION: ...] tag
        low = user_text.lower().strip()
        if any(p in low for p in ["running app", "open app", "open window", "running program"]):
            extracted = ("get_running_apps", [])
        elif "volume" in low and any(w in low for w in ["set", "half", "max", "mute", "full", "%", "percent"] + [str(n) for n in range(10)]):
            if "mute" in low:
                extracted = ("mute_toggle", [])
            elif "half" in low:
                extracted = ("set_volume", ["50"])
            elif "max" in low or "full" in low:
                extracted = ("set_volume", ["100"])
            else:
                nums = re.findall(r'\d+', low)
                extracted = ("set_volume", [nums[0] if nums else "50"])
        elif "brightness" in low:
            nums = re.findall(r'\d+', low)
            val = "50" if "half" in low else (nums[0] if nums else "50")
            extracted = ("set_brightness", [val])
        elif "screenshot" in low:
            extracted = ("take_screenshot", [])
        elif "lock screen" in low or "lock my pc" in low or "lock laptop" in low:
            extracted = ("lock_screen", [])
        elif "system info" in low or "sysinfo" in low or ("cpu" in low and "ram" in low):
            extracted = ("get_sysinfo", [])
        elif low in {"open it", "open that", "open last", "open the file", "show it"}:
            extracted = ("open_file", ["last"])
        elif low.startswith("train ") or low.startswith("learn about "):
            topic = user_text.strip()[6:].strip() if low.startswith("train ") else user_text.strip()[12:].strip()
            if topic:
                extracted = ("train", [topic])
        elif any(k in low for k in ["build an app", "build app", "create an app", "create app", "make an app", "make a web app", "build a calculator", "build a game"]):
            extracted = ("build_app", [user_text.strip(), user_text.strip()])
        elif any(k in low for k in ["create a ppt", "make a ppt", "create ppt", "generate presentation", "create a powerpoint", "make a presentation"]):
            extracted = ("generate_presentation", [user_text.strip()])
    if not extracted:
        return False

    func_name, args = extracted
    if func_name not in ACTION_DISPATCH:
        return False

    if requires_confirmation(func_name):
        action_id = str(uuid.uuid4())
        desc = f"Action: {func_name}({', '.join(args)}) — Permission to proceed, Boss?"
        _pending_actions[action_id] = {"func": func_name, "args": args}
        _js_permission(action_id, desc)
    else:
        def _run():
            step_id = str(uuid.uuid4())[:8]
            icon, label, ws_tab = WORK_STEP_META.get(func_name, ("⚡", f"Running {func_name.replace('_', ' ')}", ""))
            _js_work_step(step_id, icon, f"{label}...", "running", ws_tab)
            result = ACTION_DISPATCH[func_name](args)
            _js_work_step(step_id, "✓", f"{label} — done", "done", ws_tab)
            if ws_tab and any(k in user_text.lower() for k in ["show in the browser", "show in browser", "open browser", "show in code", "show in terminal"]):
                _js(f"window.openWorkspace && window.openWorkspace({json.dumps(ws_tab)})")
            if func_name in INFO_ACTIONS and result:
                _js_add_msg("kain", result)
                spoken = result.splitlines()[0].lstrip("# ").strip() + f", {BOSS}."
                _speak(spoken)
            else:
                _speak(result)
        threading.Thread(target=_run, daemon=True).start()
    return True

# ──────────────────────────────────────────── Wake Detection & Ear
CLAP_SAMPLE_RATE = 44100
CLAP_CHUNK       = 512
CLAP_THRESHOLD   = 0.10
CLAP_GAP_MIN_MS  = 100
CLAP_GAP_MAX_MS  = 1200

_clap_times: list[float] = []
_clap_lock = threading.Lock()

def _clap_callback(indata, frames, time_info, status):
    global _clap_times
    if _is_busy or _listening:
        return
    rms = float(np.sqrt(np.mean(indata**2)))
    if rms > CLAP_THRESHOLD:
        now = time.time()
        with _clap_lock:
            _clap_times = [t for t in _clap_times if now - t < 2.5]
            _clap_times.append(now)
            if len(_clap_times) >= 2:
                gap = (_clap_times[-1] - _clap_times[-2]) * 1000
                if CLAP_GAP_MIN_MS < gap < CLAP_GAP_MAX_MS:
                    _clap_times.clear()
                    print(f"[KAIN] Double clap detected! Gap: {gap:.0f}ms")
                    threading.Thread(target=_on_wake, args=("clap",), daemon=True).start()

def _start_clap_detection():
    try:
        with sd.InputStream(samplerate=CLAP_SAMPLE_RATE, channels=1, blocksize=CLAP_CHUNK, dtype='float32', callback=_clap_callback):
            while True:
                time.sleep(1)
    except Exception as e:
        print(f"[KAIN] Clap detection error: {e}")

def _voice_wake_loop():
    r = sr.Recognizer()
    r.energy_threshold = 1200
    r.dynamic_energy_threshold = True
    r.pause_threshold = 0.6
    wake_words = ["hey kain", "kain", "hey cain", "cain", "hey kane", "kane", "wake up", "wake up kain", "jarvis", "hey jarvis"]
    while True:
        if _is_busy or _listening:
            time.sleep(0.5)
            continue
        try:
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=0.2)
                try:
                    audio = r.listen(source, timeout=4, phrase_time_limit=4)
                except sr.WaitTimeoutError:
                    continue
            if _is_busy or _listening:
                continue
            try:
                text = r.recognize_google(audio).lower()
                if any(kw in text for kw in wake_words):
                    threading.Thread(target=_on_wake, args=("voice",), daemon=True).start()
            except (sr.UnknownValueError, sr.RequestError):
                pass
        except Exception:
            time.sleep(1.5)

_wake_cooldown = 0.0
_WAKE_COOLDOWN_SEC = 3.0

def _on_wake(source: str):
    global _wake_cooldown
    now = time.time()
    if now - _wake_cooldown < _WAKE_COOLDOWN_SEC:
        return
    _wake_cooldown = now
    print(f"[KAIN] Activated via {source.upper()}")
    if _window:
        _js("window.onWakeDetected && window.onWakeDetected()")
    time.sleep(0.6)
    _start_listening_session()

# ──────────────────────────────────────────── Voice Listening Session
def _start_listening_session():
    global _listening, _is_busy
    if _listening:
        return
    with _busy_lock:
        _listening = True
        _is_busy = True
    _js("window.onListeningStart && window.onListeningStart()")
    _js_set_status("listening")

    def _record():
        global _listening, _is_busy
        try:
            r = sr.Recognizer()
            r.pause_threshold = 0.8
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=0.2)
                try:
                    audio = r.listen(source, timeout=8, phrase_time_limit=15)
                except sr.WaitTimeoutError:
                    with _busy_lock:
                        _listening = False
                        _is_busy = False
                    _js("window.onListeningEnd && window.onListeningEnd()")
                    _js_set_status("standby")
                    return
            with _busy_lock:
                _listening = False
            _js("window.onListeningEnd && window.onListeningEnd()")
            _js_set_status("processing")
            try:
                text = r.recognize_google(audio)
                # Voice queries MUST be added to chat since user didn't type them
                _process_input(text, from_voice=True)
            except sr.UnknownValueError:
                with _busy_lock:
                    _is_busy = False
                _js_set_status("standby")
                _speak(f"I didn't catch that, {BOSS}. Could you repeat?")
            except sr.RequestError:
                with _busy_lock:
                    _is_busy = False
                _js_set_status("standby")
                _speak(f"Speech service is temporarily unavailable, {BOSS}.")
        except Exception as e:
            with _busy_lock:
                _listening = False
                _is_busy = False
            _js_set_status("standby")

    threading.Thread(target=_record, daemon=True).start()

def _process_input(text: str, from_voice: bool = False, model_mode: str = "auto"):
    print(f"[KAIN] Processing: {text} (Voice: {from_voice}, Model: {model_mode})")
    # CRUCIAL: Only add user message if from voice (UI already added typed message)
    if from_voice:
        _js_add_msg("user", text)

    _js_set_status("processing")
    reply = _think(text, model_mode=model_mode)

    display = _clean_display_text(reply)
    if not display:
        display = f"On it, {BOSS}."

    print(f"[KAIN] Reply: {display}")
    _persist_current_turn(text, display)
    _js_add_msg("kain", display)
    _js_on_response(display)

    has_action = _parse_and_execute_action(reply, user_text=text)
    if not has_action:
        threading.Thread(target=_speak, args=(display,), daemon=True).start()

# ──────────────────────────────────────────── Stats Loop
def _stats_loop():
    while True:
        try:
            bat = psutil.sensors_battery()
            stats = {
                "cpu":     psutil.cpu_percent(interval=None),
                "ram":     psutil.virtual_memory().percent,
                "disk":    psutil.disk_usage('C:\\').percent,
                "battery": round(bat.percent) if bat else -1,
                "charging": bool(bat.power_plugged) if bat else False,
                "time":    time.strftime('%H:%M:%S'),
                "date":    time.strftime('%A, %b %d %Y'),
            }
            _js_stats(stats)
        except Exception:
            pass
        time.sleep(2)

# ──────────────────────────────────────────── Python Webview JS API
class KainApi:
    def send_message(self, text: str, model_mode: str = "auto") -> dict:
        global _selected_model_mode
        _selected_model_mode = model_mode
        # from_voice=False prevents double-printing!
        threading.Thread(target=_process_input, args=(text, False, model_mode), daemon=True).start()
        return {"ok": True}

    def start_listening(self) -> dict:
        threading.Thread(target=_start_listening_session, daemon=True).start()
        return {"ok": True}

    def stop_listening(self) -> dict:
        return {"ok": True}

    def confirm_action(self, action_id: str, confirmed: bool) -> dict:
        entry = _pending_actions.pop(action_id, None)
        if not entry:
            return {"ok": False}
        if confirmed:
            func = ACTION_DISPATCH.get(entry["func"])
            if func:
                def _run():
                    res = func(entry["args"])
                    if res:
                        _js_add_msg("kain", res)
                    _speak(res)
                threading.Thread(target=_run, daemon=True).start()
        else:
            _speak(f"Action denied, {BOSS}.")
        return {"ok": True}

    def new_chat(self) -> dict:
        global _current_chat_id
        with _lock:
            _history.clear()
            _current_chat_id = str(uuid.uuid4())[:8]
        return {"ok": True, "chat_id": _current_chat_id}

    def get_chats(self) -> list[dict]:
        return _load_chats()

    def load_chat(self, chat_id: str) -> dict:
        global _current_chat_id
        chats = _load_chats()
        chat = next((c for c in chats if c.get("id") == chat_id), None)
        if not chat:
            return {"ok": False, "error": "Chat not found"}
        with _lock:
            _current_chat_id = chat_id
            _history.clear()
            for m in chat.get("messages", [])[-20:]:
                role = "assistant" if m["role"] == "kain" else "user"
                _history.append({"role": role, "content": m["text"]})
        return {"ok": True, "chat": chat}

    def delete_chat(self, chat_id: str) -> dict:
        chats = [c for c in _load_chats() if c.get("id") != chat_id]
        _save_chats(chats)
        return {"ok": True}

    # ── Customization Settings & Custom Models API ──
    def get_customization(self) -> dict:
        cfg = _load_custom_config()
        # Mask API keys for UI display while keeping full config on disk
        safe_models = []
        for m in cfg.get("custom_models", []):
            key = m.get("api_key", "")
            masked = (key[:6] + "..." + key[-4:]) if len(key) > 10 else ("***" if key else "")
            safe_models.append({**m, "api_key_masked": masked, "api_key": ""})
        return {
            "custom_instructions": cfg.get("custom_instructions", ""),
            "voice_enabled": bool(cfg.get("voice_enabled", True)),
            "custom_models": safe_models,
        }

    def save_customization(self, custom_instructions: str, voice_enabled: bool) -> dict:
        cfg = _load_custom_config()
        cfg["custom_instructions"] = custom_instructions.strip()
        cfg["voice_enabled"] = bool(voice_enabled)
        _save_custom_config(cfg)
        return {"ok": True}

    def add_custom_model(self, model_data: dict) -> dict:
        name = (model_data.get("name") or "").strip()
        model_id = (model_data.get("model_id") or "").strip()
        provider = (model_data.get("provider") or "openai_compat").strip()
        base_url = (model_data.get("base_url") or "").strip()
        api_key = (model_data.get("api_key") or "").strip()
        if not name or not model_id:
            return {"ok": False, "error": "Model Name and Model ID are required."}
        cfg = _load_custom_config()
        models = cfg.get("custom_models", [])
        entry = {
            "id": str(uuid.uuid4())[:8],
            "name": name,
            "provider": provider,
            "base_url": base_url,
            "model_id": model_id,
            "api_key": api_key,
        }
        models.append(entry)
        cfg["custom_models"] = models
        _save_custom_config(cfg)
        return {"ok": True, "id": entry["id"]}

    def delete_custom_model(self, model_id: str) -> dict:
        cfg = _load_custom_config()
        cfg["custom_models"] = [m for m in cfg.get("custom_models", []) if m.get("id") != model_id]
        _save_custom_config(cfg)
        return {"ok": True}

    def test_custom_model(self, model_data: dict) -> dict:
        try:
            res = _query_custom_model(model_data, [
                {"role": "system", "content": "Reply with 'OK' only."},
                {"role": "user", "content": "ping"},
            ])
            return {"ok": bool(res), "reply": res[:100]}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    # ── Internal Terminal, Code Place & Browser Support ──
    def terminal_exec(self, cmd: str) -> dict:
        global _terminal_cwd
        c = cmd.strip()
        if not c:
            return {"ok": True, "output": "", "cwd": str(_terminal_cwd)}
        if c.lower().startswith("cd "):
            target = c[3:].strip().strip('"').strip("'")
            new_dir = (_terminal_cwd / target).resolve() if not Path(target).is_absolute() else Path(target).resolve()
            if new_dir.exists() and new_dir.is_dir():
                _terminal_cwd = new_dir
                return {"ok": True, "output": "", "cwd": str(_terminal_cwd)}
            return {"ok": False, "output": f"Directory not found: {new_dir}", "cwd": str(_terminal_cwd)}
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", c],
                cwd=str(_terminal_cwd),
                capture_output=True,
                text=True,
                timeout=30,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            out = (res.stdout or "") + (res.stderr or "")
            return {"ok": res.returncode == 0, "output": out.strip() or "(completed with no output)", "cwd": str(_terminal_cwd)}
        except Exception as e:
            return {"ok": False, "output": f"Terminal error: {e}", "cwd": str(_terminal_cwd)}

    def code_read(self, path: str) -> dict:
        try:
            p = _resolve_path(path, must_exist=True)
            if not p.exists() or not p.is_file():
                return {"ok": False, "error": f"File not found: {p}", "path": str(p), "content": ""}
            return {"ok": True, "path": str(p), "content": p.read_text(encoding="utf-8", errors="replace")}
        except Exception as e:
            return {"ok": False, "error": str(e), "path": path, "content": ""}

    def code_save(self, path: str, content: str) -> dict:
        global _last_created_file
        try:
            p = _resolve_path(path, must_exist=False)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            _last_created_file = p
            return {"ok": True, "path": str(p)}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def code_run(self, path: str) -> dict:
        try:
            p = _resolve_path(path, must_exist=True)
            if not p.exists():
                return {"ok": False, "output": f"File not found: {p}"}
            ext = p.suffix.lower()
            if ext == ".py":
                cmd = [sys.executable, str(p)]
            elif ext == ".js":
                cmd = ["node", str(p)]
            elif ext == ".ps1":
                cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(p)]
            elif ext in {".bat", ".cmd"}:
                cmd = [str(p)]
            else:
                os.startfile(str(p))
                return {"ok": True, "output": f"Opened {p.name} in default app."}
            res = subprocess.run(
                cmd, cwd=str(p.parent), capture_output=True, text=True, timeout=30,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            out = (res.stdout or "") + (res.stderr or "")
            return {"ok": res.returncode == 0, "output": out.strip() or "(exited 0 with no output)"}
        except Exception as e:
            return {"ok": False, "output": f"Run error: {e}"}

    def get_system_stats(self) -> dict:
        bat = psutil.sensors_battery()
        return {
            "cpu":     psutil.cpu_percent(interval=None),
            "ram":     psutil.virtual_memory().percent,
            "disk":    psutil.disk_usage('C:\\').percent,
            "battery": round(bat.percent) if bat else -1,
            "time":    time.strftime('%H:%M:%S'),
            "date":    time.strftime('%A, %b %d %Y'),
        }

    def wake(self) -> dict:
        threading.Thread(target=_on_wake, args=("manual",), daemon=True).start()
        return {"ok": True}

# ──────────────────────────────────────────── Boot Greeting
def _boot_greeting():
    time.sleep(2)
    greet = f"All systems online, {BOSS}. K.A.I.N. is at your command."
    _js_add_msg("kain", greet)
    _js_on_response(greet)
    _speak(greet)

# ──────────────────────────────────────────── Main
def main():
    global _window
    print("""
  ██╗  ██╗ █████╗ ██╗███╗   ██╗
  ██║ ██╔╝██╔══██╗██║████╗  ██║
  █████╔╝ ███████║██║██╔██╗ ██║
  ██╔═██╗ ██╔══██║██║██║╚██╗██║
  ██║  ██╗██║  ██║██║██║ ╚████║
  ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝╚═╝  ╚═══╝
  Kain's AI Interface Node — ONLINE
    """)

    threading.Thread(target=_start_clap_detection, daemon=True).start()
    threading.Thread(target=_voice_wake_loop,       daemon=True).start()
    threading.Thread(target=_stats_loop,            daemon=True).start()

    api = KainApi()
    _window = webview.create_window(
        title="KAIN",
        url=UI_DIR.as_uri(),
        js_api=api,
        width=1240,
        height=820,
        resizable=True,
        frameless=False,
        on_top=False,
        background_color="#1F1E1D",
        min_size=(880, 580),
    )

    def _on_loaded():
        threading.Thread(target=_boot_greeting, daemon=True).start()

    ico_file = ROOT / "assets" / "kain_logo.ico"
    webview.start(func=_on_loaded, debug=False, icon=str(ico_file) if ico_file.exists() else None)

if __name__ == "__main__":
    main()
