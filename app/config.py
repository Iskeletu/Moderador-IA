"""Configurações da aplicação parametrizáveis por variáveis de ambiente."""

from functools import lru_cache
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações globais do serviço de moderação."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Agente Moderador de Conteúdo Textual (HITL)"
    APP_VERSION: str = "1.0.0"

    # Modelo Hugging Face e parâmetros de inferência
    MODEL_NAME: str = Field(
        default="unitary/multilingual-toxic-xlm-roberta",
        description="Identificador do modelo Hugging Face utilizado na classificação de toxicidade.",
    )
    INFERENCE_TIMEOUT_SECONDS: float = Field(
        default=15.0,
        gt=0.0,
        description="Tempo máximo (segundos) para inferência antes de acionar contenção segura.",
    )
    PRELOAD_MODEL: bool = Field(
        default=True,
        description="Se True, carrega o modelo na inicialização da aplicação.",
    )

    # Limiares da regra de negócio (zona cinzenta)
    THRESHOLD_LOW: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Score <= THRESHOLD_LOW resulta em APPROVE.",
    )
    THRESHOLD_HIGH: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Score >= THRESHOLD_HIGH resulta em BLOCK.",
    )

    # Validação de entrada (RF02)
    MAX_TEXT_LENGTH: int = Field(
        default=2000,
        ge=1,
        le=10000,
        description="Tamanho máximo permitido para o texto de entrada.",
    )

    # Persistência SQLite (RF07)
    DATABASE_PATH: str = Field(
        default="data/moderation.db",
        description="Caminho do banco SQLite embarcado.",
    )

    # Privacidade / LGPD (RNF03)
    PRIVACY_HASH_SALT: str = Field(
        default="moderador-ia-lgpd-salt-v1",
        description="Salt aplicado ao hash SHA-256 truncado de author_id.",
    )

    LOG_LEVEL: str = Field(default="INFO")

    @model_validator(mode="after")
    def validate_thresholds(self) -> "Settings":
        if self.THRESHOLD_LOW >= self.THRESHOLD_HIGH:
            raise ValueError(
                f"THRESHOLD_LOW ({self.THRESHOLD_LOW}) deve ser menor que THRESHOLD_HIGH ({self.THRESHOLD_HIGH})."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Retorna instância em cache das configurações."""
    return Settings()
