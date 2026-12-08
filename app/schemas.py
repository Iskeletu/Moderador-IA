"""Esquemas Pydantic para contratos da API e documentação no Swagger UI."""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import get_settings
from app.privacy import normalize_text


class DecisionEnum(str, Enum):
    APPROVE = "APPROVE"
    BLOCK = "BLOCK"
    REVIEW = "REVIEW"


class HumanDecisionEnum(str, Enum):
    APPROVE = "APPROVE"
    BLOCK = "BLOCK"


class ModerationStatusEnum(str, Enum):
    AUTO_DECIDED = "AUTO_DECIDED"
    PENDING = "PENDING"
    REVIEWED = "REVIEWED"


class ThresholdsUsed(BaseModel):
    low: float = Field(..., ge=0.0, le=1.0, description="Limiar inferior (<= aprova).")
    high: float = Field(..., ge=0.0, le=1.0, description="Limiar superior (>= bloqueia).")


class ModerateRequest(BaseModel):
    """Payload de entrada do endpoint POST /moderate (RF01 e RF02)."""

    text: str = Field(
        ...,
        description="Conteúdo textual a ser moderado (não pode ser vazio nem exceder o limite configurado).",
    )
    author_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Identificador do autor da mensagem (será pseudonimizado com hash SHA-256).",
    )
    timestamp: datetime = Field(
        ...,
        description="Data/hora de criação do conteúdo em formato ISO-8601.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "text": "Muito obrigado pelo atendimento rápido, o sistema funcionou perfeitamente!",
                    "author_id": "usuario_seguro_01",
                    "timestamp": "2026-12-08T10:15:00Z",
                },
                {
                    "text": "Você é um idiota completamente inútil, suma daqui seu lixo!",
                    "author_id": "usuario_toxico_02",
                    "timestamp": "2026-12-08T10:16:00Z",
                },
                {
                    "text": "É inacreditável o nível de amadorismo dessa equipe, que vergonha.",
                    "author_id": "usuario_ambiguo_03",
                    "timestamp": "2026-12-08T10:17:00Z",
                },
            ]
        }
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        settings = get_settings()
        if len(value) > settings.MAX_TEXT_LENGTH:
            raise ValueError(
                f"O texto excede o limite máximo permitido de {settings.MAX_TEXT_LENGTH} caracteres."
            )
        normalized = normalize_text(value)
        if not normalized:
            raise ValueError("O campo 'text' não pode ser vazio ou conter apenas espaços.")
        return value

    @field_validator("author_id")
    @classmethod
    def validate_author_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("O campo 'author_id' não pode ser vazio ou conter apenas espaços.")
        return value.strip()


class ModerateResponse(BaseModel):
    """Resposta do endpoint POST /moderate (RF01, RF04, RF05)."""

    moderation_id: str = Field(..., description="UUID único da análise para auditoria.")
    decision: DecisionEnum = Field(..., description="Decisão automática do motor de regras.")
    risk_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Pontuação contínua de risco [0.0, 1.0]. Pode ser nula em contenção segura.",
    )
    categories: Dict[str, float] = Field(
        default_factory=dict,
        description="Rótulos/categorias retornados pelo modelo de IA com suas respectivas pontuações.",
    )
    reason: str = Field(..., description="Justificativa em português legível para humanos.")
    status: ModerationStatusEnum = Field(
        ...,
        description="Estado da moderação: AUTO_DECIDED, PENDING (fila HITL) ou REVIEWED.",
    )
    model_version: str = Field(..., description="Nome/versão do modelo de IA utilizado.")
    thresholds_used: ThresholdsUsed = Field(..., description="Limiares aplicados na decisão.")
    processed_at: datetime = Field(..., description="Data/hora UTC de conclusão da análise.")


class ModerationDetailResponse(BaseModel):
    """Registro completo persistido no SQLite para auditoria e consulta (RF07 e RF08)."""

    moderation_id: str
    author_hash: str = Field(..., description="Hash SHA-256 truncado do author_id (LGPD).")
    masked_text: str = Field(..., description="Texto armazenado com PII mascarado.")
    risk_score: Optional[float] = None
    categories: Dict[str, float] = Field(default_factory=dict)
    decision: DecisionEnum
    final_decision: Optional[DecisionEnum] = None
    reason: str
    status: ModerationStatusEnum
    model_version: str
    thresholds_used: ThresholdsUsed
    reviewer_id: Optional[str] = None
    review_notes: Optional[str] = None
    source_timestamp: datetime
    created_at: datetime
    reviewed_at: Optional[datetime] = None
    latency_ms: float


class ReviewDecisionRequest(BaseModel):
    """Payload do moderador humano para decidir caso da fila HITL (RF06)."""

    decision: HumanDecisionEnum = Field(
        ...,
        description="Decisão final do moderador humano: APPROVE ou BLOCK.",
    )
    reviewer_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Identificador do moderador humano responsável pela revisão.",
    )
    notes: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Justificativa ou observações da decisão humana.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "decision": "APPROVE",
                    "reviewer_id": "moderador_ana_01",
                    "notes": "Crítica dura ao serviço público, porém sem ataque pessoal ou discurso de ódio.",
                }
            ]
        }
    )

    @field_validator("reviewer_id", "notes")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("O campo não pode ser vazio ou conter apenas espaços.")
        return stripped


class ReviewListResponse(BaseModel):
    """Lista de itens da fila HITL (RF06)."""

    total: int
    items: List[ModerationDetailResponse]


class HealthResponse(BaseModel):
    """Status de saúde da aplicação."""

    status: str
    app_version: str
    model_name: str
    model_loaded: bool
    thresholds: ThresholdsUsed
