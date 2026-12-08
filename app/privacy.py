"""Utilitários de privacidade (LGPD - RNF03) e normalização textual (RF02)."""

import hashlib
import re
import unicodedata

# Padrões de PII comuns no Brasil
_CPF_PATTERN = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_CNPJ_PATTERN = re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b")
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+?55[\s.-]?)?(?:\(?\d{2}\)?[\s.-]?)(?:9?\d{4}[\s.-]?\d{4})(?!\d)"
)
_WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normaliza o texto para inferência removendo caracteres de controle e espaços extras."""
    # Remove caracteres de controle (categoria Unicode 'Cc' e 'Cf'), exceto quebras/tabs virando espaço
    cleaned_chars = []
    for ch in text:
        if ch in ("\n", "\r", "\t"):
            cleaned_chars.append(" ")
        elif unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        else:
            cleaned_chars.append(ch)
    cleaned = "".join(cleaned_chars)
    return _WHITESPACE_PATTERN.sub(" ", cleaned).strip()


def mask_pii(text: str) -> str:
    """Substitui dados pessoais sensíveis (CPF, CNPJ, e-mail e telefone) por tags neutras."""
    masked = _EMAIL_PATTERN.sub("[EMAIL]", text)
    masked = _CNPJ_PATTERN.sub("[CNPJ]", masked)
    masked = _CPF_PATTERN.sub("[CPF]", masked)
    masked = _PHONE_PATTERN.sub("[TELEFONE]", masked)
    return masked


def hash_author_id(author_id: str, salt: str = "moderador-ia-lgpd-salt-v1") -> str:
    """Gera identificador pseudonimizado (SHA-256 truncado) para o autor."""
    payload = f"{salt}:{author_id.strip()}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return f"usr_{digest}"


def safe_text_log_summary(text: str) -> str:
    """Retorna apenas metadados seguros para logs técnicos (nunca o texto integral)."""
    return f"<conteudo_oculto chars={len(text)}>"
