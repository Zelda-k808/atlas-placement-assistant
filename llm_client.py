"""Unified LLM client supporting local Ollama (default) and API-key fallbacks."""
import json
import os
import re
import uuid
from typing import Any, Dict, List, Optional

import requests


class LLMClientError(RuntimeError):
    """Raised when no LLM backend is available or a request fails."""


def _parse_args(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        raw_args = raw_args.strip()
        if not raw_args:
            return {}
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _extract_inline_tool_calls(content: str) -> List[Dict[str, Any]]:
    """Fallback parser if a model emits <tool_call>{...}</tool_call> in text."""
    calls: List[Dict[str, Any]] = []
    for match in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, flags=re.DOTALL):
        try:
            obj = json.loads(match)
            name = obj.get("name") or obj.get("function", {}).get("name")
            args = obj.get("arguments") or obj.get("function", {}).get("arguments") or {}
            if name:
                calls.append({
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "name": name,
                    "arguments": _parse_args(args),
                })
        except json.JSONDecodeError:
            continue
    return calls


class LLMClient:
    """Chat-completions client with tool calling for Ollama and OpenAI-compatible APIs."""

    def __init__(self, timeout: int = 120):
        self.timeout = timeout
        self.ollama_host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "")
        self.provider = self._detect_provider()
        if self.provider == "ollama" and not self.ollama_model:
            self.ollama_model = self._pick_ollama_model()

    def _pick_ollama_model(self) -> str:
        try:
            r = requests.get(f"{self.ollama_host}/api/tags", timeout=2)
            if r.status_code == 200:
                names = [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
                for preferred in ("qwen3:8b", "qwen2.5:7b"):
                    if preferred in names:
                        return preferred
                if names:
                    return names[0]
        except requests.RequestException:
            pass
        return "qwen3:8b"

    def _ollama_reachable(self) -> bool:
        try:
            r = requests.get(f"{self.ollama_host}/api/tags", timeout=2)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def _detect_provider(self) -> str:
        forced = os.environ.get("LLM_PROVIDER", "").strip().lower()
        if forced in {"ollama", "openai", "gemini", "groq", "mlx"}:
            return forced
        if self._ollama_reachable():
            return "ollama"
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            return "gemini"
        if os.environ.get("GROQ_API_KEY"):
            return "groq"
        if self._mlx_adapter_ready():
            return "mlx"
        return "ollama"

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        if self.provider == "ollama":
            return self._chat_ollama(messages, tools)
        if self.provider == "mlx":
            return self._chat_mlx(messages, tools)
        return self._chat_openai_compat(messages, tools)

    def _mlx_adapter_ready(self) -> bool:
        adapter = os.environ.get(
            "MLX_ADAPTER",
            os.path.join(os.path.dirname(__file__), "adapters", "placement-behavior"),
        )
        return os.path.isfile(os.path.join(adapter, "adapters.safetensors"))

    def _mlx_bundle(self):
        if getattr(self, "_mlx_cached", None):
            return self._mlx_cached
        try:
            from mlx_lm import load
            from mlx_lm.generate import generate
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:
            raise LLMClientError(
                "MLX backend needs the mlx-lm environment (mlx_lm is not importable here)."
            ) from exc
        model_id = os.environ.get("MLX_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit")
        adapter = os.environ.get(
            "MLX_ADAPTER",
            os.path.join(os.path.dirname(__file__), "adapters", "placement-behavior"),
        )
        adapter_path = adapter if self._mlx_adapter_ready() else None
        model, tokenizer = load(model_id, adapter_path=adapter_path)
        self._mlx_cached = (model, tokenizer, generate, make_sampler)
        return self._mlx_cached

    def _chat_mlx(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        model, tokenizer, generate, make_sampler = self._mlx_bundle()
        templated = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
        )
        text = generate(
            model,
            tokenizer,
            prompt=templated,
            max_tokens=700,
            sampler=make_sampler(temp=0.0),
            verbose=False,
        )
        text = re.sub(r"<think>.*?</think>", "", (text or ""), flags=re.DOTALL).strip()
        parsed_calls = _extract_inline_tool_calls(text) if "<tool_call>" in text else []
        content = re.sub(r"<tool_call>\s*\{.*?\}\s*</tool_call>", "", text, flags=re.DOTALL).strip()
        raw_assistant: Dict[str, Any] = {"role": "assistant", "content": content}
        if parsed_calls:
            raw_assistant["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": call["arguments"],
                    },
                }
                for call in parsed_calls
            ]
        return {
            "content": content,
            "tool_calls": parsed_calls,
            "raw_assistant_message": raw_assistant,
        }

    def _chat_ollama(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        ollama_msgs = []
        for m in messages:
            msg_copy = dict(m)
            # Ollama expects dict arguments in historical assistant tool_calls
            if msg_copy.get("role") == "assistant" and msg_copy.get("tool_calls"):
                norm_calls = []
                for tc in msg_copy["tool_calls"]:
                    fn = tc.get("function", {})
                    norm_calls.append({
                        "function": {
                            "name": fn.get("name"),
                            "arguments": _parse_args(fn.get("arguments")),
                        }
                    })
                msg_copy["tool_calls"] = norm_calls
            ollama_msgs.append(msg_copy)

        payload: Dict[str, Any] = {
            "model": self.ollama_model,
            "messages": ollama_msgs,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_ctx": 8192,
            },
        }
        if "qwen3" in self.ollama_model.lower():
            payload["think"] = False
        if tools:
            payload["tools"] = tools

        try:
            resp = requests.post(
                f"{self.ollama_host}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMClientError(f"Ollama request failed: {exc}") from exc

        data = resp.json()
        msg = data.get("message", {}) or {}
        content = re.sub(r"<think>.*?</think>", "", (msg.get("content") or ""), flags=re.DOTALL).strip()
        raw_calls = msg.get("tool_calls") or []

        parsed_calls: List[Dict[str, Any]] = []
        for tc in raw_calls:
            fn = tc.get("function", {})
            name = fn.get("name")
            if name:
                parsed_calls.append({
                    "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    "name": name,
                    "arguments": _parse_args(fn.get("arguments")),
                })

        if not parsed_calls and "<tool_call>" in content:
            parsed_calls = _extract_inline_tool_calls(content)

        raw_assistant = {"role": "assistant", "content": content}
        if raw_calls:
            raw_assistant["tool_calls"] = raw_calls

        return {
            "content": content,
            "tool_calls": parsed_calls,
            "raw_assistant_message": raw_assistant,
        }

    def _chat_openai_compat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        if self.provider == "openai":
            url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
            api_key = os.environ["OPENAI_API_KEY"]
            model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        elif self.provider == "gemini":
            url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"]
            model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        elif self.provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            api_key = os.environ["GROQ_API_KEY"]
            model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
        else:
            raise LLMClientError(f"Unsupported provider: {self.provider}")

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMClientError(f"{self.provider} API request failed: {exc}") from exc

        data = resp.json()
        msg = data["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        raw_calls = msg.get("tool_calls") or []

        parsed_calls: List[Dict[str, Any]] = []
        for tc in raw_calls:
            fn = tc.get("function", {})
            name = fn.get("name")
            if name:
                parsed_calls.append({
                    "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    "name": name,
                    "arguments": _parse_args(fn.get("arguments")),
                })

        raw_assistant: Dict[str, Any] = {"role": "assistant", "content": content}
        if raw_calls:
            raw_assistant["tool_calls"] = raw_calls

        return {
            "content": content,
            "tool_calls": parsed_calls,
            "raw_assistant_message": raw_assistant,
        }
