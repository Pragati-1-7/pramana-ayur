"""AyurParam generator backends.

AyurParam is the ONLY free-text generator in the system. It explains; it never decides
truth (verifier) or safety (rule engine).

Backends (env PRAMANA_LLM):
  transformers : load bharatgenai/AyurParam with HF Transformers (GPU or CPU)
  ollama       : call a local Ollama server (model name in PRAMANA_OLLAMA_MODEL, GGUF build)
  llamacpp     : in-process llama.cpp with the AyurParam Q4_K_M GGUF (hosted CPU demo)
  remote       : POST to another Pramana-Ayur /generate endpoint (e.g. a Colab/GPU box)
  extractive   : no LLM - compose the answer from verified verse translations
  auto (default): try transformers -> ollama -> extractive
If a backend fails or times out, the pipeline falls back to `extractive` and says so in the UI.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request

MODEL_ID = os.environ.get("AYURPARAM_MODEL", "bharatgenai/AyurParam")
MAX_NEW = int(os.environ.get("PRAMANA_MAX_NEW_TOKENS", "220"))
CTX_CHAR_BUDGET = int(os.environ.get("PRAMANA_CTX_CHARS", "3600"))  # ~1.2k tokens - fits 2,048 window

INSTRUCTION = (
    "Answer using ONLY the context verses. Write 3-5 short sentences in {lang}. "
    "End EVERY sentence with the verse ID it comes from in square brackets, e.g. [Ch.Su.1.60]. "
    "Do not write Sanskrit. If the context does not answer the question, reply exactly: NOT_IN_SOURCES."
)


def build_context(verses, budget: int = CTX_CHAR_BUDGET) -> str:
    """Evidence compression: translation + compact tags only (no Sanskrit), packed to budget."""
    parts, used = [], 0
    for v in verses:
        chunk = f"[{v.id}] {v.en}"
        if used + len(chunk) > budget:
            # half-verse compression: keep first clause
            chunk = f"[{v.id}] {v.en.split(';')[0][: max(0, budget - used - 20)]}"
            if len(chunk) < 40:
                break
        parts.append(chunk)
        used += len(chunk) + 1
    return "\n".join(parts)


def build_prompt(question: str, verses, lang: str = "English") -> str:
    ctx = build_context(verses)
    return f"<context> {ctx}\n{INSTRUCTION.format(lang=lang)} <user> {question} <assistant>"


class Generator:
    name = "base"

    def available(self) -> bool:
        return True

    def generate(self, prompt: str, max_new_tokens: int = MAX_NEW) -> str:
        raise NotImplementedError


class TransformersGen(Generator):
    name = "ayurparam-transformers"
    _lock = threading.Lock()
    _model = None
    _tok = None

    def available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception:
            return False
        if os.environ.get("PRAMANA_LLM", "auto").lower() == "transformers":
            return True
        # in auto mode only use Transformers if the weights are already downloaded
        try:
            from huggingface_hub import try_to_load_from_cache  # type: ignore
            return isinstance(try_to_load_from_cache(MODEL_ID, "config.json"), str)
        except Exception:
            return False

    def _load(self):
        with self._lock:
            if TransformersGen._model is None:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
                dtype = torch.bfloat16 if (torch.cuda.is_available() or os.environ.get("PRAMANA_BF16_CPU") == "1") else torch.float32
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL_ID, trust_remote_code=True, torch_dtype=dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                )
                model.eval()
                TransformersGen._tok, TransformersGen._model = tok, model
        return TransformersGen._tok, TransformersGen._model

    def generate(self, prompt: str, max_new_tokens: int = MAX_NEW) -> str:
        import torch
        tok, model = self._load()
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=2048 - max_new_tokens).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 repetition_penalty=1.1, eos_token_id=tok.eos_token_id, use_cache=True)
        text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return text.split("<user>")[0].strip()


class OllamaGen(Generator):
    name = "ayurparam-ollama"

    def __init__(self):
        self.host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        self.model = os.environ.get("PRAMANA_OLLAMA_MODEL", "hf.co/A-Aryam/AyurParam-GGUF:Q4_K_M")

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=2) as r:
                tags = json.loads(r.read())
            return any(m.get("name", "").split(":")[0] == self.model.split(":")[0] for m in tags.get("models", []))
        except Exception:
            return False

    def generate(self, prompt: str, max_new_tokens: int = MAX_NEW) -> str:
        body = json.dumps({"model": self.model, "prompt": prompt, "raw": True, "stream": False,
                           "options": {"temperature": 0.2, "num_predict": max_new_tokens, "num_ctx": 2048,
                                       "stop": ["<user>", "<context>"]}}).encode()
        req = urllib.request.Request(self.host + "/api/generate", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=int(os.environ.get("PRAMANA_LLM_TIMEOUT", "120"))) as r:
            return json.loads(r.read()).get("response", "").strip()


class LlamaCppGen(Generator):
    """In-process llama.cpp (CPU) - used for the hosted demo (HF Space). PRAMANA_LLM=llamacpp"""
    name = "ayurparam-llamacpp"
    _llm = None
    _lock = threading.Lock()

    def available(self) -> bool:
        try:
            import llama_cpp  # noqa: F401
            return True
        except Exception:
            return False

    def _load(self):
        with self._lock:
            if LlamaCppGen._llm is None:
                from llama_cpp import Llama
                LlamaCppGen._llm = Llama.from_pretrained(
                    repo_id=os.environ.get("AYURPARAM_GGUF_REPO", "A-Aryam/AyurParam-GGUF"),
                    filename=os.environ.get("AYURPARAM_GGUF_FILE", "AyurParam_Q4_K_M.gguf"),
                    n_ctx=2048, n_threads=int(os.environ.get("PRAMANA_THREADS", os.cpu_count() or 2)), verbose=False)
        return LlamaCppGen._llm

    def generate(self, prompt: str, max_new_tokens: int = MAX_NEW) -> str:
        llm = self._load()
        out = llm(prompt, max_tokens=max_new_tokens, temperature=0.2, stop=["<user>", "<context>"])
        return out["choices"][0]["text"].strip()


class RemoteGen(Generator):
    name = "ayurparam-remote"

    def __init__(self):
        self.url = os.environ.get("PRAMANA_REMOTE_URL", "").rstrip("/")

    def available(self) -> bool:
        return bool(self.url)

    def generate(self, prompt: str, max_new_tokens: int = MAX_NEW) -> str:
        body = json.dumps({"prompt": prompt, "max_new_tokens": max_new_tokens}).encode()
        req = urllib.request.Request(self.url + "/api/generate", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=int(os.environ.get("PRAMANA_LLM_TIMEOUT", "120"))) as r:
            return json.loads(r.read()).get("text", "")


class ExtractiveGen(Generator):
    """Deterministic fallback: never hallucinates because it only restates verse translations."""
    name = "extractive"


def pick_generator() -> Generator:
    choice = os.environ.get("PRAMANA_LLM", "auto").lower()
    order = {"transformers": [TransformersGen], "ollama": [OllamaGen], "remote": [RemoteGen], "llamacpp": [LlamaCppGen],
             "extractive": [], "auto": [RemoteGen, OllamaGen, LlamaCppGen, TransformersGen]}.get(choice, [])
    for cls in order:
        g = cls()
        try:
            if g.available():
                return g
        except Exception:
            continue
    return ExtractiveGen()


def timed(fn, *a, **kw):
    t = time.perf_counter()
    r = fn(*a, **kw)
    return r, (time.perf_counter() - t) * 1000
