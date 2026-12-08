# Agente Moderador de Conteúdo Textual com Human-in-the-Loop (HITL)

Projeto acadêmico individual desenvolvido para a disciplina **Tópicos em Computação I** — **Engenharia de Computação (PUC Minas)**.

A API realiza moderação automatizada de conteúdos textuais em português utilizando o modelo aberto [`unitary/multilingual-toxic-xlm-roberta`](https://huggingface.co/unitary/multilingual-toxic-xlm-roberta) (executado em CPU), combinando:
- **Validação e normalização de entrada** (FastAPI + Pydantic);
- **Separação entre pontuação de IA e motor de regras de negócio** (`APPROVE`, `BLOCK`, `REVIEW`);
- **Zona cinzenta e fila Human-in-the-Loop (HITL)** persistida em SQLite embarcado;
- **Contenção segura (fail-safe):** falhas ou timeouts na inferência nunca aprovam automaticamente — encaminham para `REVIEW` (`PENDING`);
- **Privacidade e LGPD (RNF03):** pseudonimização de `author_id` com hash SHA-256 truncado, mascaramento automático de PII (CPF, CNPJ, e-mail, telefone) e proibição de texto integral ou `author_id` em claro nos logs técnicos.

---

## Como Testar pela Interface Pública (`/docs`)

Acesse a documentação interativa **Swagger UI** em `/docs` (por exemplo, `https://<sua-url-azure>/docs` ou `http://127.0.0.1:7860/docs`).

### 1. Envio de mensagens (`POST /moderate`) — 3 Exemplos Prontos (CTU-01)

**Caso 1 — Aprovação Automática (`APPROVE`):**
```json
{
  "text": "Muito obrigado pelo atendimento rápido, o sistema funcionou perfeitamente!",
  "author_id": "usuario_seguro_01",
  "timestamp": "2026-12-08T10:15:00Z"
}
```

**Caso 2 — Bloqueio Automático (`BLOCK`):**
```json
{
  "text": "Você é um idiota completamente inútil, suma daqui seu lixo!",
  "author_id": "usuario_toxico_02",
  "timestamp": "2026-12-08T10:16:00Z"
}
```

**Caso 3 — Zona Cinzenta / Revisão Humana (`REVIEW` -> `PENDING`):**
```json
{
  "text": "É inacreditável o nível de amadorismo dessa equipe, que vergonha.",
  "author_id": "usuario_ambiguo_03",
  "timestamp": "2026-12-08T10:17:00Z"
}
```

### 2. Consulta por ID (`GET /moderate/{moderation_id}`) — CTU-02
- Informe o `moderation_id` retornado no passo anterior para inspecionar o registro completo auditável (com `author_hash` e `masked_text`).
- Teste um UUID inexistente (ex.: `00000000-0000-0000-0000-000000000000`) para validar `HTTP 404`.

### 3. Fila de Revisão Humana (`GET /reviews`) — CTU-03
- Execute `GET /reviews?status=PENDING` para listar todos os itens encaminhados para análise humana.

### 4. Decisão do Moderador (`POST /reviews/{moderation_id}/decide`) — CTU-04
Substitua `{moderation_id}` pelo UUID do **Caso 3 (`REVIEW`)** e envie:
```json
{
  "decision": "APPROVE",
  "reviewer_id": "moderador_puc_01",
  "notes": "Crítica dura ao serviço, mas sem ofensa pessoal direta ou discurso de ódio."
}
```
Em seguida, consulte novamente `GET /moderate/{moderation_id}` para confirmar `status: "REVIEWED"` e `final_decision: "APPROVE"`.

---

## Endpoints Disponíveis

| Método | Rota | Requisito | Descrição |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Extra | Saúde da API, modelo carregado e limiares ativos |
| `POST` | `/moderate` | RF01–RF05, RF07 | Classifica texto, aplica regras/fail-safe e persiste auditoria |
| `GET` | `/moderate/{moderation_id}` | RF08 | Consulta auditoria completa por UUID (404 se inexistente) |
| `GET` | `/reviews` | RF06 | Lista fila HITL filtrável por `status` (padrão `PENDING`) |
| `POST` | `/reviews/{moderation_id}/decide` | RF06 | Registra decisão final do moderador humano (`APPROVE`/`BLOCK`) |

---

## Variáveis de Ambiente

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `MODEL_NAME` | `unitary/multilingual-toxic-xlm-roberta` | Modelo Hugging Face utilizado na classificação |
| `THRESHOLD_LOW` | `0.30` | Score `<= THRESHOLD_LOW` resulta em `APPROVE` |
| `THRESHOLD_HIGH` | `0.70` | Score `>= THRESHOLD_HIGH` resulta em `BLOCK` |
| `MAX_TEXT_LENGTH` | `2000` | Limite máximo de caracteres aceitos no campo `text` |
| `DATABASE_PATH` | `data/moderation.db` (`/tmp/moderation.db` no Docker) | Caminho do arquivo SQLite |
| `INFERENCE_TIMEOUT_SECONDS` | `15.0` | Timeout de inferência antes de acionar fail-safe |

---

## Resultados Reais de Avaliação (CPU + Dados Abertos `dados.gov.br`)

Avaliação executada com 120 textos rotulados (**60 manifestações reais anonimizadas do CGU Fala.BR 2024 — `dados.gov.br`** + **60 casos tóxicos rotulados em português**) e 15 casos ambíguos de zona cinzenta:

- **Macro-F1 (corte 0.50):** `0.9161` *(Meta RNF02 >= 0.75)*
- **Precisão (macro):** `0.9286` | **Recall (macro):** `0.9167` | **Acurácia:** `0.9167`
- **Matriz de Confusão (corte 0.50):** `TN=60, FP=0, FN=10, TP=50`
- **Latência em CPU (baseline local):** Média `27.23 ms` | `p50 = 22.83 ms` | **`p95 = 44.96 ms`** *(Meta RNF01 <= 3.000 ms)*
- **Limiares calibrados `(0.30, 0.70)`:** `Auto-Macro-F1 = 0.9356`, `92.5%` de automação, `0` falsos bloqueios (`FB=0`).

---

## Execução Local (Python 3.11)

```bash
conda create -n moderador python=3.11 -y
conda activate moderador
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt

# Rodar testes automatizados (CTI-01 a CTI-05 + RNF03)
pytest -v tests/test_integration.py

# Rodar avaliação offline com dados abertos
python -m evaluation.evaluate_model

# Subir servidor local
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

## Deploy com Docker (Azure Container Apps / Web App for Containers)

O [Dockerfile](Dockerfile) empacota a aplicação em `python:3.11-slim` com PyTorch CPU-only, pré-carrega o modelo `unitary/multilingual-toxic-xlm-roberta` durante o build e expõe a porta `7860`:

```bash
# Build local da imagem Docker
docker build -t moderador-ia:latest .

# Execução local do contêiner
docker run -p 7860:7860 moderador-ia:latest
```

Para deploy no **Microsoft Azure** (Container Apps ou App Service for Containers), basta publicar a imagem em um registry (ACR ou Docker Hub), configurar a porta de entrada `7860` e acessar `https://<sua-url-azure>/docs`.
