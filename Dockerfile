FROM python:3.11-slim

# Evita arquivos .pyc e garante flush imediato de logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_NAME="unitary/multilingual-toxic-xlm-roberta" \
    THRESHOLD_LOW="0.30" \
    THRESHOLD_HIGH="0.70" \
    DATABASE_PATH="/tmp/moderation.db" \
    HF_HOME="/home/user/.cache/huggingface"

# Cria usuário não-root UID 1000 exigido pelo Hugging Face Spaces
RUN useradd -m -u 1000 user

WORKDIR /app

# Instala PyTorch CPU-only primeiro (imagem muito menor e sem dependências CUDA)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copia o código da aplicação
COPY --chown=user:user app ./app

# Garante permissões de cache do Hugging Face para UID 1000
RUN mkdir -p /home/user/.cache/huggingface && chown -R user:user /home/user /app

USER user

# Pré-baixa o modelo no build para startup rápido no Hugging Face Spaces
RUN python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; \
    AutoTokenizer.from_pretrained('unitary/multilingual-toxic-xlm-roberta'); \
    AutoModelForSequenceClassification.from_pretrained('unitary/multilingual-toxic-xlm-roberta')"

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
