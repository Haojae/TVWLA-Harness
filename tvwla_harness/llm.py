"""Multimodal Vision-Language Model client for TVWLA-Harness.

Supports OpenAI Responses API (streamed SSE) and Chat Completions API.
All endpoint/credential settings come from environment variables or a local ``.env`` file
beside this module (never printed, logged, or embedded in errors):

  TVWLA_LLM_BASE_URL   (or OPENAI_BASE_URL)
  TVWLA_LLM_API_KEY    (or OPENAI_API_KEY)
  TVWLA_LLM_MODEL      e.g. gpt-6.3-astra
  TVWLA_LLM_EFFORT     low | medium | high | xhigh
  TVWLA_LLM_API_MODE   auto | responses | chat
  TVWLA_LLM_HEADERS    optional JSON dict of extra HTTP headers
  TVWLA_LLM_PROXY      optional HTTPS proxy URL
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_ENV_LOADED = False
_ENV_LOCK = threading.Lock()
_USAGE_LOCK = threading.Lock()
_POST_SEM = threading.Semaphore(max(1, int(os.environ.get("TVWLA_LLM_CONCURRENCY", "8"))))

_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE)
_KEY_RE = re.compile(r"sk-[A-Za-z0-9._\-]+")


def _scrub(msg: str) -> str:
    msg = _URL_RE.sub("<redacted-url>", msg)
    msg = _BEARER_RE.sub(r"\1<redacted>", msg)
    msg = _KEY_RE.sub("<redacted-key>", msg)
    return msg


def _load_env_file() -> None:
    global _ENV_LOADED
    with _ENV_LOCK:
        if _ENV_LOADED:
            return
        path = os.environ.get("TVWLA_ENV_FILE", os.path.join(_HERE, ".env"))
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        _ENV_LOADED = True


def image_to_data_url(rgb: np.ndarray, fmt: str = "JPEG", max_side: int = 1024) -> str:
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if max_side and max(img.size) > max_side:
        s = max_side / float(max(img.size))
        img = img.resize((max(1, int(img.size[0] * s)), max(1, int(img.size[1] * s))), Image.BILINEAR)
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        img.save(buf, format="PNG")
        mime = "image/png"
    else:
        img.save(buf, format="JPEG", quality=92)
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class LLMError(RuntimeError):
    pass


class VLMClient:
    """Stateless multimodal VLM client with per-episode token/cost accounting."""

    def __init__(
        self,
        effort: Optional[str] = None,
        timeout_s: float = 180.0,
        retries: Optional[int] = None,
        max_episode_cost_usd: float = 180.0,
    ) -> None:
        _load_env_file()
        self.base_url = (
            os.environ.get("TVWLA_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""
        ).rstrip("/")
        self.api_key = os.environ.get("TVWLA_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.model = os.environ.get("TVWLA_LLM_MODEL", "gpt-6.3-astra")
        self.effort = (effort or os.environ.get("TVWLA_LLM_EFFORT", "medium")).lower()
        self.api_mode = os.environ.get("TVWLA_LLM_API_MODE", "responses").lower()
        self.proxy = os.environ.get("TVWLA_LLM_PROXY", "") or os.environ.get("https_proxy", "")
        try:
            self.extra_headers = json.loads(os.environ.get("TVWLA_LLM_HEADERS", "") or "{}")
        except ValueError:
            self.extra_headers = {}
        self.timeout_s = float(timeout_s)
        self.retries = int(retries if retries is not None else os.environ.get("TVWLA_LLM_RETRIES", "7"))
        self.max_episode_cost_usd = float(max_episode_cost_usd)
        self.curl = shutil.which("curl") or "/usr/bin/curl"
        self.usage_log = os.environ.get("TVWLA_USAGE_LOG", "")
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_calls = 0
        self.estimated_cost_usd = 0.0
        if not self.base_url or not self.api_key:
            raise LLMError("LLM endpoint configuration missing (TVWLA_LLM_BASE_URL / TVWLA_LLM_API_KEY)")

    def ask(
        self,
        text: str,
        images: Sequence[np.ndarray] = (),
        *,
        system: str = "",
        effort: Optional[str] = None,
        image_detail: str = "high",
        tag: str = "",
    ) -> str:
        if self.estimated_cost_usd >= self.max_episode_cost_usd:
            raise LLMError(f"Episode cost safety cap reached ({self.estimated_cost_usd:.2f} USD)")
        if self.api_mode == "chat":
            return self._ask_chat(text, images, system=system, effort=effort, image_detail=image_detail, tag=tag)
        return self._ask_responses(text, images, system=system, effort=effort, image_detail=image_detail, tag=tag)

    def _ask_responses(
        self,
        text: str,
        images: Sequence[np.ndarray],
        *,
        system: str,
        effort: Optional[str],
        image_detail: str,
        tag: str,
    ) -> str:
        content: List[Dict[str, Any]] = [{"type": "input_text", "text": text}]
        for im in images:
            content.append({"type": "input_image", "image_url": image_to_data_url(im), "detail": image_detail})
        inputs: List[Dict[str, Any]] = []
        if system:
            inputs.append({"role": "system", "content": [{"type": "input_text", "text": system}]})
        inputs.append({"role": "user", "content": content})
        payload: Dict[str, Any] = {
            "model": self.model,
            "input": inputs,
            "stream": True,
            "store": False,
            "reasoning": {"effort": (effort or self.effort)},
        }
        return self._post_with_retry("/responses", payload, sse=True, tag=tag, n_img=len(images))

    def _ask_chat(
        self,
        text: str,
        images: Sequence[np.ndarray],
        *,
        system: str,
        effort: Optional[str],
        image_detail: str,
        tag: str,
    ) -> str:
        content: List[Dict[str, Any]] = [{"type": "text", "text": text}]
        for im in images:
            content.append({"type": "image_url", "image_url": {"url": image_to_data_url(im), "detail": image_detail}})
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "reasoning_effort": (effort or self.effort),
        }
        return self._post_with_retry("/chat/completions", payload, sse=False, tag=tag, n_img=len(images))

    def _post_with_retry(self, route: str, payload: Dict[str, Any], *, sse: bool, tag: str, n_img: int) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(self.retries):
            try:
                t0 = time.time()
                text_out, usage = self._post(route, payload, sse=sse)
                self._account(tag, usage, time.time() - t0, n_img)
                if text_out.strip():
                    return text_out
                last_err = LLMError("empty VLM answer")
            except Exception as exc:  # noqa: BLE001
                last_err = LLMError(_scrub(str(exc)))
            time.sleep(min(20.0, 2.0 * (2**attempt)) + random.uniform(0.0, 1.0))
        raise LLMError(f"VLM call failed after {self.retries} attempts: {last_err}")

    def ask_json(self, text: str, images: Sequence[np.ndarray] = (), **kw) -> Any:
        last: Optional[Exception] = None
        prompt = text
        for _ in range(3):
            answer = self.ask(prompt, images, **kw)
            try:
                return parse_json_answer(answer)
            except ValueError as exc:
                last = exc
                prompt = text + "\n\nYour previous answer was not valid JSON. Return strictly valid JSON only."
        raise LLMError(f"no valid JSON in VLM answer: {last}")

    def _post(self, route: str, payload: Dict[str, Any], *, sse: bool) -> Tuple[str, Dict[str, Any]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if sse else "application/json",
        }
        headers.update({str(k): str(v) for k, v in self.extra_headers.items()})
        cfg = [f'url = "{self.base_url}{route}"']
        for k, v in headers.items():
            cfg.append('header = "%s: %s"' % (k, v.replace("\\", "\\\\").replace('"', '\\"')))
        if self.proxy and not self.base_url.startswith(("http://127.0.0.1", "http://localhost")):
            cfg.append(f'proxy = "{self.proxy}"')
        cfg += [
            "silent",
            "show-error",
            "connect-timeout = 25",
            "no-buffer",
            f"max-time = {int(self.timeout_s)}",
            'write-out = "\\n__HTTP_STATUS__:%{http_code}\\n"',
        ]
        fd, path = tempfile.mkstemp(prefix="tvwla_llm_", suffix=".cfg")
        try:
            os.chmod(path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(cfg) + "\n")
            with _POST_SEM:
                proc = subprocess.run(
                    [self.curl, "--config", path, "--data-binary", "@-"],
                    input=json.dumps(payload).encode("utf-8"),
                    capture_output=True,
                    timeout=self.timeout_s + 20,
                    check=False,
                )
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        if proc.returncode != 0:
            raise LLMError(f"curl rc={proc.returncode}: {_scrub(proc.stderr.decode(errors='replace')[:200])}")
        status, lines = 0, []
        for ln in proc.stdout.decode("utf-8", errors="replace").splitlines():
            if ln.startswith("__HTTP_STATUS__:"):
                status = int(ln.split(":", 1)[1] or 0)
            else:
                lines.append(ln)
        if status != 200:
            raise LLMError(f"HTTP {status}: {_scrub(' '.join(lines)[:280])}")
        if sse:
            return _parse_sse(lines)
        doc = json.loads("\n".join(lines))
        msg = doc["choices"][0]["message"]["content"]
        if isinstance(msg, list):
            msg = "".join(p.get("text", "") for p in msg if isinstance(p, dict))
        return str(msg or ""), doc.get("usage") or {}

    def _account(self, tag: str, usage: Dict[str, Any], sec: float, n_img: int) -> None:
        self.total_calls += 1
        in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        self.total_input_tokens += in_tok
        self.total_output_tokens += out_tok
        # Conservative upper-bound cost estimate ($15/M input, $60/M output) for safety cap enforcement.
        self.estimated_cost_usd += (in_tok * 15.0 + out_tok * 60.0) / 1_000_000.0
        if not self.usage_log:
            return
        rec = {
            "ts": round(time.time(), 2),
            "tag": tag,
            "model": self.model,
            "sec": round(sec, 2),
            "images": n_img,
            "usage": usage,
        }
        with _USAGE_LOCK:
            with open(self.usage_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")


def _parse_sse(lines: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
    chunks: List[str] = []
    completed: Optional[Dict[str, Any]] = None
    error = ""
    for raw in lines:
        ln = raw.strip()
        if not ln.startswith("data:"):
            continue
        data = ln[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            ev = json.loads(data)
        except ValueError:
            continue
        kind = str(ev.get("type") or "")
        if kind == "response.output_text.delta":
            chunks.append(str(ev.get("delta") or ""))
        elif kind == "response.completed":
            completed = ev.get("response") or {}
        elif kind in ("error", "response.failed"):
            error = _scrub(json.dumps(ev)[:280])
    if error and not chunks and not completed:
        raise LLMError(error)
    text = "".join(chunks)
    if not text and completed:
        for item in completed.get("output") or ():
            for c in item.get("content") or ():
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    text += str(c["text"])
    return text, (completed.get("usage") or {}) if completed else {}


def parse_json_answer(text: str) -> Any:
    s = text.strip()
    if "```" in s:
        parts = s.split("```")
        for block in parts[1::2]:
            b = block.strip()
            if b.startswith("json"):
                b = b[4:].strip()
            try:
                return json.loads(b)
            except ValueError:
                pass
    try:
        return json.loads(s)
    except ValueError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = s.find(open_c), s.rfind(close_c)
        if i != -1 and j > i:
            try:
                return json.loads(s[i : j + 1])
            except ValueError:
                pass
    raise ValueError(f"could not extract JSON from: {s[:240]}")
