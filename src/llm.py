"""
Unified LLM Client supporting:
  1. Gemini API ('gemini') — default model: gemini-3.5-flash-lite (requires GEMINI_API_KEY)
  2. Groq API ('groq') — default model: llama-3.3-70b-versatile (requires GROQ_API_KEY)
  3. Local HuggingFace Transformers ('hf') — default model: google/flan-t5-base
     (zero API key, 100% reproducible CPU/GPU execution via HuggingFace transformers)

Tracks net request latency, retry/backoff wait time, token usage, effective model version,
and estimated USD cost per query.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import requests
import torch

# Published per-1M-token USD Standard pricing for transparent cost accounting
# Note: gemini-2.5-flash was deprecated effective Dec 1, 2026 and routes to gemini-3.5-flash-lite.
MODEL_PRICING_USD_PER_1M = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "google/flan-t5-base": {"input": 0.00, "output": 0.00},
}


@dataclass
class LLMResponse:
    text: str
    model: str
    backend: str
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    cost_usd: float
    retry_wait_sec: float = 0.0


class LLMClient:
    def __init__(
        self,
        backend: str = "hf",
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ):
        self.backend = backend.lower()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._hf_tok = None
        self._hf_mod = None

        if self.backend == "gemini":
            self.model = model or "gemini-3.5-flash-lite"
            self.api_key = os.getenv("GEMINI_API_KEY")
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY environment variable is required for --backend gemini.")
        elif self.backend == "groq":
            self.model = model or "llama-3.3-70b-versatile"
            self.api_key = os.getenv("GROQ_API_KEY")
            if not self.api_key:
                raise RuntimeError("GROQ_API_KEY environment variable is required for --backend groq.")
        elif self.backend == "hf":
            self.model = model or "google/flan-t5-base"
            self._init_local_hf()
        else:
            raise ValueError(f"Unknown backend '{backend}'. Choose from: gemini, groq, hf")

    def _init_local_hf(self):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._hf_tok = AutoTokenizer.from_pretrained(self.model)
        self._hf_mod = AutoModelForSeq2SeqLM.from_pretrained(self.model)
        self._hf_mod.eval()

    def _compute_cost(self, prompt_tokens: int, completion_tokens: int, model_name: Optional[str] = None) -> float:
        key = model_name or self.model
        rates = MODEL_PRICING_USD_PER_1M.get(key) or MODEL_PRICING_USD_PER_1M.get(
            self.model, {"input": 0.0, "output": 0.0}
        )
        return (prompt_tokens * rates["input"] + completion_tokens * rates["output"]) / 1_000_000.0

    @staticmethod
    def _extract_retry_delay(resp: requests.Response) -> Optional[float]:
        """Extract server-suggested retry delay in seconds from headers or JSON error payload."""
        ra = resp.headers.get("Retry-After")
        if ra:
            try:
                return max(1.0, float(ra))
            except ValueError:
                pass
        m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', resp.text)
        if m:
            return max(1.0, float(m.group(1)))
        return None

    def _post_with_retry(
        self,
        url: str,
        payload: dict,
        headers: Optional[dict] = None,
        timeout: int = 45,
        max_retries: int = 8,
    ) -> Tuple[requests.Response, float, float]:
        """POST JSON with exponential backoff; returns (response, final_req_latency_sec, total_sleep_sec)."""
        total_sleep = 0.0
        for attempt in range(max_retries + 1):
            t_req0 = time.perf_counter()
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
                req_lat = time.perf_counter() - t_req0
            except requests.exceptions.RequestException as exc:
                if attempt >= max_retries:
                    raise
                delay = min(30.0, 2.0 * (2 ** attempt))
                print(
                    f"  [LLM] Request error ({self.backend}): {exc}; retrying in {delay:.1f}s "
                    f"(attempt {attempt + 1}/{max_retries})...",
                    flush=True,
                )
                time.sleep(delay)
                total_sleep += delay
                continue

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                suggested = self._extract_retry_delay(resp)
                if resp.status_code == 429 and (
                    (suggested is not None and suggested > 120.0)
                    or ("GenerateRequestsPerDay" in resp.text and (suggested is None or suggested > 120.0))
                ):
                    raise RuntimeError(
                        f"Daily quota exhausted for {self.backend} ({self.model}); "
                        f"retryDelay={suggested}s. Details: {resp.text[:300]}"
                    )
                delay = min(90.0, suggested + 1.0) if suggested is not None else min(60.0, 4.0 * (2 ** attempt))
                print(
                    f"  [LLM] HTTP {resp.status_code} ({self.backend}), sleeping {delay:.1f}s "
                    f"(attempt {attempt + 1}/{max_retries})...",
                    flush=True,
                )
                time.sleep(delay)
                total_sleep += delay
                continue

            resp.raise_for_status()
            return resp, req_lat, total_sleep

        raise RuntimeError(f"Exhausted {max_retries} retries for backend '{self.backend}'.")

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        effective_model = self.model
        retry_wait_sec = 0.0

        if self.backend == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent"
            )
            # Key goes in a header so it never appears in URLs, logs or exception messages.
            g_headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": self.temperature,
                    "maxOutputTokens": self.max_tokens,
                },
            }
            resp, latency, retry_wait_sec = self._post_with_retry(url, headers=g_headers, payload=payload, timeout=45)
            data = resp.json()
            effective_model = data.get("modelVersion") or self.model
            candidates = data.get("candidates") or []
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            usage = data.get("usageMetadata", {})
            p_tok = int(usage.get("promptTokenCount", len(user_prompt.split()) * 1.3))
            c_tok = int(usage.get("candidatesTokenCount", len(text.split()) * 1.3)) + int(
                usage.get("thoughtsTokenCount", 0)
            )
            if "totalTokenCount" in usage:
                c_tok = max(c_tok, int(usage["totalTokenCount"]) - p_tok)

        elif self.backend == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            resp, latency, retry_wait_sec = self._post_with_retry(url, headers=headers, payload=payload, timeout=45)
            data = resp.json()
            effective_model = data.get("model") or self.model
            text = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            p_tok = int(usage.get("prompt_tokens", len(user_prompt.split()) * 1.3))
            c_tok = int(usage.get("completion_tokens", len(text.split()) * 1.3))

        else:  # local HuggingFace flan-t5-base (relative pos embeddings support 768 tokens cleanly)
            t0 = time.perf_counter()
            inp = self._hf_tok(user_prompt, return_tensors="pt", truncation=True, max_length=768)
            p_tok = int(inp["input_ids"].shape[1])
            with torch.no_grad():
                out_ids = self._hf_mod.generate(
                    **inp,
                    max_new_tokens=64,
                    num_beams=1,
                    do_sample=False,
                )
            text = self._hf_tok.decode(out_ids[0], skip_special_tokens=True).strip()
            c_tok = int(out_ids.shape[1])
            latency = time.perf_counter() - t0

        cost = self._compute_cost(p_tok, c_tok, model_name=effective_model)
        return LLMResponse(
            text=text,
            model=effective_model,
            backend=self.backend,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_sec=latency,
            cost_usd=cost,
            retry_wait_sec=retry_wait_sec,
        )
