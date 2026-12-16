"""Caramel-2's local web page (Linux PyTorch harness)."""

import argparse
import html
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import soundfile as sf

from caramel import VOICES, CaramelEngine, default_out_dir, default_weights_dir, download_weights

MAX_REQUEST_BYTES = 1_000_000

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Caramel-2</title>
<style>
  :root {
    --serif: "Linux Libertine", Georgia, Times, "Source Serif Pro", serif;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    --mono: Menlo, Consolas, "Liberation Mono", monospace;
    --bg: #ffffff;
    --fg: #202122;
    --muted: #54595d;
    --rule: #a2a9b1;
    --border: #c8ccd1;
    --surface: #f8f9fa;
    --surface-2: #eaecf0;
    --link: #0645ad;
    --link-visited: #0b0080;
    --err: #ba0000;
  }
  [data-theme="dark"] {
    --bg: #101418;
    --fg: #eaecf0;
    --muted: #a2a9b1;
    --rule: #54595d;
    --border: #404244;
    --surface: #202122;
    --surface-2: #27292d;
    --link: #88a3e8;
    --link-visited: #a799cd;
    --err: #fd7865;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    font-size: 15px;
    line-height: 1.6;
  }
  main {
    max-width: 740px;
    margin: 0 auto;
    padding: 36px 24px 72px;
  }
  .top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 0.15em;
    margin-bottom: 0.35em;
  }
  h1, h2 {
    font-family: var(--serif);
    font-weight: 400;
    color: var(--fg);
    line-height: 1.3;
    margin: 0;
  }
  h1 { font-size: 1.85em; }
  h2 {
    font-size: 1.4em;
    margin-top: 1.6em;
    margin-bottom: 0.5em;
    padding-bottom: 0.12em;
    border-bottom: 1px solid var(--rule);
  }
  .subtitle {
    color: var(--muted);
    font-size: 13px;
    margin: 0 0 1.4em;
  }
  a, .link-btn {
    color: var(--link);
    text-decoration: underline;
    text-underline-offset: 2px;
    background: none;
    border: 0;
    padding: 0;
    font: inherit;
    cursor: pointer;
  }
  a:visited { color: var(--link-visited); }
  .theme-toggle { font-size: 13px; color: var(--muted); text-decoration: underline; }
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 16px;
    margin: 0.75em 0;
    font-size: 14px;
  }
  .row label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }
  input[type="radio"] { accent-color: var(--fg); margin: 0; }
  textarea {
    width: 100%;
    min-height: 120px;
    padding: 10px 12px;
    border: 1px solid var(--border);
    border-radius: 0;
    background: var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    font-size: 15px;
    line-height: 1.55;
    resize: vertical;
  }
  textarea:focus, input[type="number"]:focus {
    outline: 1px solid var(--fg);
    border-color: var(--fg);
  }
  input[type="number"], select {
    padding: 3px 6px;
    border: 1px solid var(--border);
    border-radius: 0;
    background: var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    font-size: 13px;
  }
  input[type="number"] { width: 82px; font-family: var(--mono); }
  .tools {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin: 0.5em 0 1em;
    font-size: 13px;
    color: var(--muted);
  }
  .tools-line {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .sep { color: var(--border); }
  details { margin: 0.4em 0 0.8em; font-size: 13px; color: var(--muted); }
  summary { cursor: pointer; user-select: none; color: var(--link); text-decoration: underline; text-underline-offset: 2px; display: inline; }
  .adv { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; margin-top: 0.6em; color: var(--fg); }
  code {
    font-family: var(--mono);
    font-size: 0.88em;
    background: var(--surface);
    border: 1px solid var(--surface-2);
    padding: 1px 4px;
  }
  button.primary {
    background: var(--surface);
    color: var(--fg);
    border: 1px solid var(--rule);
    border-radius: 0;
    padding: 6px 16px;
    font-family: var(--sans);
    font-size: 14px;
    cursor: pointer;
  }
  button.primary:hover:not(:disabled) { background: var(--surface-2); }
  button.primary:disabled { opacity: 0.55; cursor: wait; }
  #status {
    margin: 0.7em 0;
    font-size: 13px;
    color: var(--muted);
    min-height: 1.4em;
  }
  #status.error { color: var(--err); }
  table.wikitable {
    width: 100%;
    border-collapse: collapse;
    border: 1px solid var(--rule);
    background: var(--surface);
    font-size: 14px;
    margin-top: 0.75em;
  }
  table.wikitable th, table.wikitable td {
    border: 1px solid var(--rule);
    padding: 6px 8px;
    vertical-align: middle;
  }
  table.wikitable th {
    background: var(--surface-2);
    font-weight: 400;
    text-align: left;
  }
  .mono { font-family: var(--mono); font-size: 12.5px; }
  audio { height: 32px; width: 230px; display: block; }
  .empty { color: var(--muted); font-size: 14px; margin: 0.5em 0; }
</style>
</head>
<body>
<main>
  <div class="top">
    <h1>Caramel-2</h1>
    <button type="button" class="link-btn theme-toggle" id="themeBtn">dark</button>
  </div>
  <p class="subtitle">Local speech synthesis on Linux (__DEVICE_LABEL__). Outputs are saved to <code>__OUT_DIR__</code>.</p>

  <form id="form">
    <div class="row">
      <span>Voice:</span>
      <label><input type="radio" name="voice" value="caramel-2-female" checked> caramel-2-female</label>
      <label><input type="radio" name="voice" value="caramel-2-male"> caramel-2-male</label>
      <span class="sep">|</span>
      <label>Tone
        <select id="style" name="style">
          <option value="normal" selected>Normal</option>
          <option value="thinking">Thinking</option>
          <option value="happy">Happy</option>
          <option value="excited">Excited</option>
          <option value="serious">Serious</option>
          <option value="shout">Shout</option>
        </select>
      </label>
      <label>Seed <input type="number" id="seed" name="seed" value="697" min="0" max="4294967295"></label>
    </div>

    <textarea id="text" name="text" required placeholder="Type text to speak...">Hey, have you got a minute? I was, um, just calling to check in.</textarea>

    <div class="tools">
      <div class="tools-line">
        <span>Pauses:</span>
        <button type="button" class="link-btn" data-insert="<p:200>">200 ms</button>
        <button type="button" class="link-btn" data-insert="<p:500>">500 ms</button>
        <button type="button" class="link-btn" data-insert="<p:900>">900 ms</button>
        <span class="sep">|</span>
        <span>Hesitations:</span>
        <button type="button" class="link-btn" data-insert="um,">um,</button>
        <button type="button" class="link-btn" data-insert="uh,">uh,</button>
        <button type="button" class="link-btn" data-insert="...">...</button>
        <button type="button" class="link-btn" data-insert="I... I">I... I</button>
        <button type="button" class="link-btn" data-insert="a... a">a... a</button>
        <button type="button" class="link-btn" data-insert="wait...">wait...</button>
      </div>
      <div class="tools-line">
        <span>Examples:</span>
        <button type="button" class="link-btn" data-sample="checkin">Check-in</button>
        <button type="button" class="link-btn" data-sample="goodnews">Good news</button>
        <button type="button" class="link-btn" data-sample="honest">Honest</button>
        <button type="button" class="link-btn" data-sample="thinking">Thinking</button>
        <button type="button" class="link-btn" data-sample="serious">Serious</button>
        <button type="button" class="link-btn" data-sample="shout">Shout</button>
      </div>
    </div>

    <details>
      <summary>Sampling options</summary>
      <div class="adv">
        <label>Guidance
          <select id="schedule" name="schedule">
            <option value="cosine125_180" selected>Cosine 1.25 → 1.80 (default)</option>
            <option value="cosine130_185">Cosine 1.30 → 1.85 (crisp)</option>
            <option value="linear120_185">Linear 1.20 → 1.85</option>
            <option value="flat125">Flat 1.25 (relaxed)</option>
          </select>
        </label>
        <label>Steps
          <select id="steps" name="steps">
            <option value="16" selected>16 (best quality)</option>
            <option value="10">10 (faster)</option>
          </select>
        </label>
        <label>Best of
          <select id="best_of" name="best_of">
            <option value="4" selected>4 (auto-select cleanest)</option>
            <option value="2">2 (balanced)</option>
            <option value="1">1 (single seed)</option>
          </select>
        </label>
      </div>
    </details>

    <div class="row">
      <button type="submit" class="primary" id="submitBtn">Generate</button>
      <span id="status" role="status" aria-live="polite"></span>
    </div>
  </form>

  <h2>Generations</h2>
  <div id="list"></div>
</main>
<script>
const form = document.getElementById('form');
const textEl = document.getElementById('text');
const statusEl = document.getElementById('status');
const submitBtn = document.getElementById('submitBtn');
const listEl = document.getElementById('list');
const themeBtn = document.getElementById('themeBtn');

function setTheme(t) {
  document.documentElement.dataset.theme = t;
  themeBtn.textContent = t === 'dark' ? 'light' : 'dark';
  localStorage.setItem('caramel-theme', t);
}
setTheme(localStorage.getItem('caramel-theme') || 'light');
themeBtn.onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

const SAMPLES = {
  checkin: { style: 'normal', text: "Hey, have you got a minute? I was, um, just about to put the kettle on, and I missed hearing your voice." },
  goodnews: { style: 'excited', text: "Wait, hold on... you got the apartment? The one with the little balcony? Oh, I'm so happy for you!" },
  honest: { style: 'normal', text: "Do I miss you? <p:500> Yeah... I... I do. Especially on Sundays. Do you ever reach for your phone without thinking?" },
  thinking: { style: 'thinking', text: "Okay, look, um... <p:500> let me think about that for a second. I... I think you should take the offer, honestly." },
  serious: { style: 'serious', text: "Listen to me. <p:500> Don't rush this decision. Take tonight to sleep on it, and call me in the morning." },
  shout: { style: 'shout', text: "Hey! Over here! <p:200> Stay right there, I'm crossing the street!" },
};

for (const btn of document.querySelectorAll('[data-insert]')) {
  btn.onclick = () => {
    const pos = textEl.selectionEnd;
    const token = btn.dataset.insert;
    const before = textEl.value.slice(0, pos);
    const after = textEl.value.slice(pos);
    const glue = token === '...';
    const l = !glue && before && !/\s$/.test(before) ? ' ' : '';
    const r = after && !/^\s/.test(after) ? ' ' : '';
    textEl.setRangeText(l + token + r, pos, pos, 'end');
    textEl.focus();
  };
}

for (const btn of document.querySelectorAll('[data-sample]')) {
  btn.onclick = () => {
    const s = SAMPLES[btn.dataset.sample];
    textEl.value = s.text;
    document.getElementById('style').value = s.style;
    textEl.focus();
  };
}

function renderList(items, autoplayName = null) {
  if (!items.length) {
    listEl.innerHTML = '<p class="empty">No generations yet.</p>';
    return;
  }
  const rows = items.map(it => `
    <tr>
      <td class="mono">${it.name}</td>
      <td>${it.duration.toFixed(2)} s</td>
      <td><audio controls preload="metadata" src="/generations/${encodeURIComponent(it.name)}" ${it.name === autoplayName ? 'autoplay' : ''}></audio></td>
      <td><a href="/generations/${encodeURIComponent(it.name)}" download="${it.name}">Download</a></td>
    </tr>`).join('');
  listEl.innerHTML = `<table class="wikitable"><thead><tr><th>File</th><th>Length</th><th>Audio</th><th>Save</th></tr></thead><tbody>${rows}</tbody></table>`;
}

async function loadList(autoplayName = null) {
  const res = await fetch('/api/list');
  const data = await res.json();
  renderList(data.items || [], autoplayName);
}

form.onsubmit = async (e) => {
  e.preventDefault();
  const voice = form.elements.voice.value;
  const style = document.getElementById('style').value;
  const schedule = document.getElementById('schedule').value;
  const steps = Number(document.getElementById('steps').value) || 16;
  const best_of = Number(document.getElementById('best_of').value) || 4;
  const text = textEl.value.trim();
  const seed = Number(document.getElementById('seed').value) || 697;
  if (!text) return;
  submitBtn.disabled = true;
  statusEl.className = '';
  statusEl.textContent = best_of > 1 ? `Generating best of ${best_of}...` : 'Generating...';
  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, voice, style, schedule, steps, seed, best_of}),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Generation failed.');
    statusEl.textContent = `Saved ${data.name} (${data.duration.toFixed(2)} s in ${data.elapsed.toFixed(2)} s).`;
    await loadList(data.name);
  } catch (err) {
    statusEl.className = 'error';
    statusEl.textContent = err.message;
  } finally {
    submitBtn.disabled = false;
  }
};

loadList();
</script>
</body>
</html>
"""


def _list_generations(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(out_dir.glob("*.wav"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            info = sf.info(str(p))
            items.append({"name": p.name, "duration": info.duration})
        except Exception:
            continue
    return items


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, mime: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(200, "text/html; charset=utf-8", self.server.html_bytes)
        elif self.path == "/api/list":
            items = _list_generations(self.server.out_dir)
            self._send(200, "application/json", json.dumps({"items": items}).encode("utf-8"))
        elif self.path.startswith("/generations/"):
            name = Path(unquote(self.path[len("/generations/") :])).name
            f = self.server.out_dir / name
            if f.is_file() and f.suffix == ".wav":
                self._send(200, "audio/wav", f.read_bytes())
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._from_local_page():
            self._send(403, "application/json", b'{"error":"Use the local page."}')
            return
        if self.path != "/api/generate":
            self._send(404, "application/json", b'{"error":"Not found"}')
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= MAX_REQUEST_BYTES:
                raise ValueError("The text is empty or too long.")
            req = json.loads(self.rfile.read(n))
            text = str(req.get("text", "")).strip()
            voice = req.get("voice", VOICES[0])
            style = req.get("style", "normal")
            schedule = req.get("schedule", "cosine125_180")
            steps = int(req.get("steps", 16))
            seed = int(req.get("seed", 697))
            best_of = max(1, min(4, int(req.get("best_of", 4))))
            path, duration, elapsed = self.server.model.submit(
                self.server.engine.generate,
                text,
                voice=voice,
                seed=seed,
                steps=steps,
                style=style,
                schedule=schedule,
                best_of=best_of,
            ).result()
            body = json.dumps({"name": path.name, "duration": duration, "elapsed": elapsed}).encode("utf-8")
            self._send(200, "application/json", body)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr, flush=True)
            self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))

    def _from_local_page(self):
        # Prevent cross-site requests from triggering speech generation.
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if self.headers.get_content_type() != "application/json":
            return False
        port = self.server.server_port
        if self.server.bind_host in ("127.0.0.1", "localhost"):
            return host in (f"127.0.0.1:{port}", f"localhost:{port}") and origin in (None, f"http://{host}")
        # When explicitly bound to a LAN/Tailscale interface, still enforce same-origin.
        return bool(host) and origin in (None, f"http://{host}", f"https://{host}")


def main():
    parser = argparse.ArgumentParser(description="Caramel-2 local web interface (Linux PyTorch harness).")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Port to listen on (default: 7860).")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, rocm, cpu, or mps (default: auto).")
    parser.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16", "fp32"), help="Model compute dtype.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile for flow steps.")
    parser.add_argument("--weights-dir", type=Path, default=None, help="Directory holding Caramel-2 weights.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory for generated WAV files.")
    parser.add_argument("--download", action="store_true", help="Download weights from Hugging Face if missing.")
    args = parser.parse_args()

    weights_dir = args.weights_dir or default_weights_dir()
    out_dir = args.out_dir or default_out_dir()
    if args.download or not (weights_dir / "model.safetensors").exists():
        if args.download:
            download_weights(weights_dir)
        else:
            parser.error(
                f"the model isn't in {weights_dir}. Run with --download (or `caramel-download`) first."
            )

    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        parser.error(f"can't bind {args.host}:{args.port} ({exc.strerror}). Try another port with --port.")

    print("Loading Caramel-2...", flush=True)
    t0 = time.perf_counter()
    model = ThreadPoolExecutor(max_workers=1)
    engine = model.submit(
        CaramelEngine,
        weights_dir=weights_dir,
        device=args.device,
        dtype=args.dtype,
        compile_model=args.compile,
        out_dir=out_dir,
    ).result()
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s on {engine.device_label}. "
        f"Open http://{args.host}:{args.port}",
        flush=True,
    )

    rendered_html = (
        HTML_TEMPLATE.replace("__DEVICE_LABEL__", html.escape(engine.device_label))
        .replace("__OUT_DIR__", html.escape(str(out_dir)))
    )
    server.engine = engine
    server.model = model
    server.out_dir = out_dir
    server.bind_host = args.host
    server.html_bytes = rendered_html.encode("utf-8")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
