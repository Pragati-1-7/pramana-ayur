# Default image = Hugging Face Space (Docker SDK, free CPU) - AyurParam runs in-process via llama.cpp
FROM python:3.11-slim
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt huggingface_hub \
 && pip install --no-cache-dir llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
COPY --chown=user . .
USER user
ENV HOME=/home/user PORT=7860 PRAMANA_LLM=llamacpp PRAMANA_MAX_NEW_TOKENS=160 HF_HOME=/home/user/.cache/huggingface
# warm the model at build time so the first request is fast (set WARM=0 to skip)
ARG WARM=1
RUN [ "$WARM" = "0" ] || python -c "from huggingface_hub import hf_hub_download as d; d('A-Aryam/AyurParam-GGUF','AyurParam_Q4_K_M.gguf')"
EXPOSE 7860
CMD ["python", "-m", "pramana", "--port", "7860"]
