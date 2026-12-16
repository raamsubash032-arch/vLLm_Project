# nanoserve, CPU image. Small and portable; fine for the 0.5B model and for demos.
#
#   docker build -t nanoserve .
#   docker run -p 8000:8000 -v hf-cache:/models nanoserve
#   open http://localhost:8000/dashboard
#
# Weights download from Hugging Face on first start into the /models volume and are reused after.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HOME=/models
WORKDIR /app

# CPU-only PyTorch wheels: about 200 MB instead of several GB of CUDA libraries.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md ./
COPY nanoserve ./nanoserve
RUN pip install ".[serve]"

RUN useradd --create-home --uid 1000 app && mkdir -p /models && chown app /models
USER app
VOLUME /models
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

ENTRYPOINT ["python", "-m", "nanoserve.server", "--host", "0.0.0.0", "--port", "8000"]
CMD ["--model", "Qwen/Qwen2.5-0.5B-Instruct", "--dtype", "float32", "--served-model-name", "nanoserve"]
