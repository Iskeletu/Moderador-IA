"""Aplicação FastAPI do Agente Moderador de Conteúdo Textual com HITL."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
import time
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request, status

from app.config import Settings, get_settings
from app.database import DatabaseError, ModerationRepository
from app.moderator import ModerationService, ToxicityClassifier
from app.privacy import hash_author_id, mask_pii, normalize_text, safe_text_log_summary
from app.schemas import (
    HealthResponse,
    ModerateRequest,
    ModerateResponse,
    ModerationDetailResponse,
    ModerationStatusEnum,
    ReviewDecisionRequest,
    ReviewListResponse,
    ThresholdsUsed,
)

logger = logging.getLogger("moderador_ia")


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def create_app(
    settings: Optional[Settings] = None,
    classifier: Optional[ToxicityClassifier] = None,
    repository: Optional[ModerationRepository] = None,
) -> FastAPI:
    """Factory da aplicação FastAPI (facilita injeção de dependências em testes)."""
    cfg = settings or get_settings()
    _configure_logging(cfg.LOG_LEVEL)

    repo = repository or ModerationRepository(cfg.DATABASE_PATH)
    clf = classifier or ToxicityClassifier(model_name=cfg.MODEL_NAME)
    service = ModerationService(
        classifier=clf,
        threshold_low=cfg.THRESHOLD_LOW,
        threshold_high=cfg.THRESHOLD_HIGH,
        timeout_seconds=cfg.INFERENCE_TIMEOUT_SECONDS,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        repo.init_db()
        if cfg.PRELOAD_MODEL and not clf.is_loaded:
            try:
                clf.load()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Não foi possível pré-carregar o modelo na inicialização (%s). "
                    "O serviço seguirá ativo com contenção segura.",
                    type(exc).__name__,
                )
        yield
        service.shutdown()

    app = FastAPI(
        title=cfg.APP_NAME,
        version=cfg.APP_VERSION,
        description=(
            "API REST para moderação automatizada de conteúdo textual em português com "
            "zona cinzenta, Human-in-the-Loop (HITL), mascaramento LGPD e contenção segura (fail-safe). "
            "Projeto acadêmico — Engenharia de Computação (PUC Minas — Tópicos em Computação I)."
        ),
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.repository = repo
    app.state.classifier = clf
    app.state.moderation_service = service

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["Monitoramento"],
        summary="Verifica saúde da API, modelo carregado e limiares ativos",
    )
    def health_check(request: Request) -> HealthResponse:
        app_cfg: Settings = request.app.state.settings
        app_clf: ToxicityClassifier = request.app.state.classifier
        return HealthResponse(
            status="ok",
            app_version=app_cfg.APP_VERSION,
            model_name=app_cfg.MODEL_NAME,
            model_loaded=app_clf.is_loaded,
            thresholds=ThresholdsUsed(
                low=app_cfg.THRESHOLD_LOW,
                high=app_cfg.THRESHOLD_HIGH,
            ),
        )

    @app.post(
        "/moderate",
        response_model=ModerateResponse,
        status_code=status.HTTP_200_OK,
        tags=["Moderação"],
        summary="Analisa conteúdo textual e aplica regras de decisão / HITL (RF01 a RF05, RF07)",
    )
    def moderate_content(payload: ModerateRequest, request: Request) -> ModerateResponse:
        start_time = time.perf_counter()
        app_cfg: Settings = request.app.state.settings
        app_repo: ModerationRepository = request.app.state.repository
        app_service: ModerationService = request.app.state.moderation_service

        moderation_id = str(uuid4())
        normalized_text = normalize_text(payload.text)
        masked_text = mask_pii(normalized_text)
        author_hash = hash_author_id(payload.author_id, salt=app_cfg.PRIVACY_HASH_SALT)

        # RNF03: logs técnicos jamais registram author_id em texto puro nem conteúdo integral
        logger.info(
            "Iniciando moderação | moderation_id=%s | author_hash=%s | payload=%s",
            moderation_id,
            author_hash,
            safe_text_log_summary(normalized_text),
        )

        outcome = app_service.moderate(normalized_text)
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        processed_at = datetime.now(timezone.utc)

        record = {
            "moderation_id": moderation_id,
            "author_hash": author_hash,
            "masked_text": masked_text,
            "risk_score": outcome.risk_score,
            "categories": outcome.categories,
            "decision": outcome.decision.value,
            "final_decision": outcome.final_decision.value if outcome.final_decision else None,
            "reason": outcome.reason,
            "status": outcome.status.value,
            "model_version": app_cfg.MODEL_NAME,
            "threshold_low": app_cfg.THRESHOLD_LOW,
            "threshold_high": app_cfg.THRESHOLD_HIGH,
            "source_timestamp": payload.timestamp.isoformat(),
            "created_at": processed_at.isoformat(),
            "latency_ms": latency_ms,
        }

        try:
            app_repo.save_moderation(record)
        except DatabaseError as exc:
            logger.error(
                "Falha de persistência ao salvar moderação | moderation_id=%s | erro=%s",
                moderation_id,
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Erro temporário ao persistir auditoria da moderação. Tente novamente.",
            ) from exc

        logger.info(
            "Moderação concluída | moderation_id=%s | author_hash=%s | decision=%s | status=%s | latency_ms=%.2f",
            moderation_id,
            author_hash,
            outcome.decision.value,
            outcome.status.value,
            latency_ms,
        )

        return ModerateResponse(
            moderation_id=moderation_id,
            decision=outcome.decision,
            risk_score=outcome.risk_score,
            categories=outcome.categories,
            reason=outcome.reason,
            status=outcome.status,
            model_version=app_cfg.MODEL_NAME,
            thresholds_used=ThresholdsUsed(
                low=app_cfg.THRESHOLD_LOW,
                high=app_cfg.THRESHOLD_HIGH,
            ),
            processed_at=processed_at,
        )

    @app.get(
        "/moderate/{moderation_id}",
        response_model=ModerationDetailResponse,
        tags=["Moderação"],
        summary="Consulta o registro completo de uma moderação pelo UUID (RF08)",
    )
    def get_moderation_by_id(moderation_id: str, request: Request) -> ModerationDetailResponse:
        app_repo: ModerationRepository = request.app.state.repository
        try:
            record = app_repo.get_moderation(moderation_id)
        except DatabaseError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Erro ao consultar base de auditoria.",
            ) from exc

        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Moderação '{moderation_id}' não encontrada.",
            )
        return ModerationDetailResponse(**record)

    @app.get(
        "/reviews",
        response_model=ReviewListResponse,
        tags=["Revisão Humana (HITL)"],
        summary="Lista casos da fila de revisão humana filtráveis por status (RF06)",
    )
    def list_review_queue(
        request: Request,
        status_filter: Optional[ModerationStatusEnum] = Query(
            default=ModerationStatusEnum.PENDING,
            alias="status",
            description="Filtra a fila pelo status (padrão: PENDING). Envie vazio/nulo com all=true para todos os casos REVIEW.",
        ),
        include_all: bool = Query(
            default=False,
            description="Quando true, retorna todos os casos encaminhados para REVIEW (PENDING e REVIEWED).",
        ),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> ReviewListResponse:
        app_repo: ModerationRepository = request.app.state.repository
        effective_status = None if include_all else (status_filter.value if status_filter else None)
        try:
            items = app_repo.list_reviews(status=effective_status, limit=limit, offset=offset)
        except DatabaseError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Erro ao consultar fila de revisão humana.",
            ) from exc

        return ReviewListResponse(
            total=len(items),
            items=[ModerationDetailResponse(**item) for item in items],
        )

    @app.post(
        "/reviews/{moderation_id}/decide",
        response_model=ModerationDetailResponse,
        tags=["Revisão Humana (HITL)"],
        summary="Registra decisão final do moderador humano para item pendente (RF06)",
    )
    def decide_review_item(
        moderation_id: str,
        payload: ReviewDecisionRequest,
        request: Request,
    ) -> ModerationDetailResponse:
        app_repo: ModerationRepository = request.app.state.repository
        reviewed_at = datetime.now(timezone.utc).isoformat()
        try:
            updated = app_repo.decide_review(
                moderation_id=moderation_id,
                final_decision=payload.decision.value,
                reviewer_id=payload.reviewer_id,
                review_notes=payload.notes,
                reviewed_at=reviewed_at,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        except DatabaseError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Erro ao registrar decisão humana.",
            ) from exc

        if not updated:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Moderação '{moderation_id}' não encontrada na fila HITL.",
            )

        logger.info(
            "Revisão humana concluída | moderation_id=%s | final_decision=%s | reviewer_id=%s",
            moderation_id,
            payload.decision.value,
            payload.reviewer_id,
        )
        return ModerationDetailResponse(**updated)

    return app


app = create_app()
