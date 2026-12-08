"""Testes de integração automatizados (CTI-01 a CTI-05 + RNF03 + HITL/RF06-RF08)."""

from datetime import datetime, timezone
import logging
from typing import Dict, Optional
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.database import DatabaseError, ModerationRepository
from app.main import create_app
from app.moderator import ClassificationResult


class FakeClassifier:
    """Classificador determinístico para testes rápidos e isolados de integração."""

    def __init__(self, score: float = 0.05, categories: Optional[Dict[str, float]] = None, exc: Optional[Exception] = None):
        self.model_name = "unitary/multilingual-toxic-xlm-roberta"
        self.score = score
        self.categories = categories or {"toxic": score}
        self.exc = exc
        self.is_loaded = True
        self.call_count = 0

    def load(self) -> None:
        self.is_loaded = True

    def predict(self, normalized_text: str) -> ClassificationResult:
        self.call_count += 1
        if self.exc is not None:
            raise self.exc
        return ClassificationResult(risk_score=self.score, categories=self.categories)


def _build_client(tmp_path, classifier, threshold_low=0.30, threshold_high=0.70):
    db_file = str(tmp_path / "test_moderation.db")
    settings = Settings(
        DATABASE_PATH=db_file,
        THRESHOLD_LOW=threshold_low,
        THRESHOLD_HIGH=threshold_high,
        PRELOAD_MODEL=False,
    )
    repo = ModerationRepository(db_file)
    app = create_app(settings=settings, classifier=classifier, repository=repo)
    return TestClient(app), repo


def _sample_timestamp() -> str:
    return datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc).isoformat()


def test_cti_01_safe_text_approves_and_persists(tmp_path):
    """CTI-01: Texto seguro/conforme -> HTTP 200, decision == APPROVE, persistido no SQLite."""
    clf = FakeClassifier(score=0.04, categories={"toxic": 0.04})
    client, _ = _build_client(tmp_path, clf)

    with client:
        resp = client.post(
            "/moderate",
            json={
                "text": "Muito obrigado pelo suporte, a plataforma está excelente!",
                "author_id": "cidadao_001",
                "timestamp": _sample_timestamp(),
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "APPROVE"
        assert body["status"] == "AUTO_DECIDED"
        assert body["risk_score"] == 0.04
        assert body["reason"]
        assert body["moderation_id"]
        assert body["thresholds_used"] == {"low": 0.30, "high": 0.70}

        # Confirma persistência no SQLite via RF08
        detail_resp = client.get(f"/moderate/{body['moderation_id']}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["decision"] == "APPROVE"
        assert detail["final_decision"] == "APPROVE"
        assert detail["author_hash"].startswith("usr_")
        assert "cidadao_001" not in detail["author_hash"]


def test_cti_02_toxic_text_blocks_with_reason_and_persists(tmp_path):
    """CTI-02: Texto explicitamente ofensivo/tóxico -> HTTP 200, decision == BLOCK, reason preenchido e persistido."""
    clf = FakeClassifier(score=0.94, categories={"toxic": 0.94})
    client, _ = _build_client(tmp_path, clf)

    with client:
        resp = client.post(
            "/moderate",
            json={
                "text": "Você é um completo idiota e lixo humano, suma daqui!",
                "author_id": "autor_ofensivo_99",
                "timestamp": _sample_timestamp(),
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "BLOCK"
        assert body["status"] == "AUTO_DECIDED"
        assert body["risk_score"] == 0.94
        assert "bloqueado" in body["reason"].lower()

        detail_resp = client.get(f"/moderate/{body['moderation_id']}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["final_decision"] == "BLOCK"


def test_cti_03_ambiguous_text_routes_to_hitl_queue_and_allows_human_decision(tmp_path):
    """CTI-03: Texto ambíguo/zona cinzenta -> HTTP 200, decision == REVIEW, status PENDING na fila HITL."""
    clf = FakeClassifier(score=0.52, categories={"toxic": 0.52})
    client, _ = _build_client(tmp_path, clf)

    with client:
        resp = client.post(
            "/moderate",
            json={
                "text": "Esse atendimento é uma vergonha, parece brincadeira de mau gosto.",
                "author_id": "autor_zona_cinzenta",
                "timestamp": _sample_timestamp(),
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "REVIEW"
        assert body["status"] == "PENDING"
        assert body["risk_score"] == 0.52
        mod_id = body["moderation_id"]

        # Confirma entrada na fila HITL (GET /reviews)
        reviews_resp = client.get("/reviews")
        assert reviews_resp.status_code == 200
        reviews_data = reviews_resp.json()
        assert reviews_data["total"] == 1
        assert reviews_data["items"][0]["moderation_id"] == mod_id
        assert reviews_data["items"][0]["status"] == "PENDING"

        # Decisão humana (POST /reviews/{id}/decide)
        decide_resp = client.post(
            f"/reviews/{mod_id}/decide",
            json={
                "decision": "APPROVE",
                "reviewer_id": "mod_humano_01",
                "notes": "Crítica forte ao serviço, sem ofensa pessoal direta.",
            },
        )
        assert decide_resp.status_code == 200
        decided = decide_resp.json()
        assert decided["status"] == "REVIEWED"
        assert decided["final_decision"] == "APPROVE"
        assert decided["reviewer_id"] == "mod_humano_01"
        assert decided["reviewed_at"] is not None

        # Fila PENDING agora deve estar vazia
        assert client.get("/reviews").json()["total"] == 0


def test_cti_04_inference_failure_triggers_failsafe_review_never_approve(tmp_path):
    """CTI-04: Falha na inferência -> contenção segura (decision == REVIEW, status PENDING, nunca APPROVE)."""
    clf = FakeClassifier(exc=RuntimeError("Erro simulado de memória/modelo"))
    client, _ = _build_client(tmp_path, clf)

    with client:
        resp = client.post(
            "/moderate",
            json={
                "text": "Mensagem enviada durante instabilidade do modelo de IA.",
                "author_id": "autor_failsafe",
                "timestamp": _sample_timestamp(),
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "REVIEW"
        assert body["decision"] != "APPROVE"
        assert body["status"] == "PENDING"
        assert body["risk_score"] is None
        assert "falha técnica" in body["reason"].lower()

        # Deve estar na fila HITL
        reviews_resp = client.get("/reviews")
        assert reviews_resp.status_code == 200
        assert any(item["moderation_id"] == body["moderation_id"] for item in reviews_resp.json()["items"])


@pytest.mark.parametrize(
    "invalid_payload",
    [
        # Texto vazio / apenas espaços
        {"text": "     \n\t   ", "author_id": "u1", "timestamp": _sample_timestamp()},
        # Texto acima de 2000 caracteres
        {"text": "a" * 2001, "author_id": "u1", "timestamp": _sample_timestamp()},
        # Campo obrigatório faltando (author_id)
        {"text": "Texto válido", "timestamp": _sample_timestamp()},
        # Campo obrigatório faltando (timestamp)
        {"text": "Texto válido", "author_id": "u1"},
        # Timestamp inválido
        {"text": "Texto válido", "author_id": "u1", "timestamp": "data-invalida"},
    ],
)
def test_cti_05_invalid_payload_returns_422_without_calling_model(tmp_path, invalid_payload):
    """CTI-05: Payload inválido -> HTTP 422 sem acionar o modelo de inferência."""
    clf = FakeClassifier(score=0.10)
    client, _ = _build_client(tmp_path, clf)

    with client:
        resp = client.post("/moderate", json=invalid_payload)
        assert resp.status_code == 422
        assert clf.call_count == 0


def test_rnf03_privacy_logs_and_pii_masking(tmp_path, caplog):
    """Extra RNF03 (LGPD): Logs técnicos não expõem author_id em claro nem conteúdo integral; PII é mascarado no SQLite."""
    clf = FakeClassifier(score=0.05)
    client, _ = _build_client(tmp_path, clf)

    raw_author = "maria.silva.secreta.98765"
    raw_text = (
        "Olá, meu CPF é 123.456.789-00, meu email é maria.silva@exemplo.com.br "
        "e meu telefone é (31) 99876-5432. Mensagem confidencial exclusiva!"
    )

    with caplog.at_level(logging.DEBUG, logger="moderador_ia"):
        with client:
            resp = client.post(
                "/moderate",
                json={
                    "text": raw_text,
                    "author_id": raw_author,
                    "timestamp": _sample_timestamp(),
                },
            )
            assert resp.status_code == 200
            mod_id = resp.json()["moderation_id"]

            # Verifica que o texto salvo no SQLite tem PII mascarado
            detail = client.get(f"/moderate/{mod_id}").json()
            assert "123.456.789-00" not in detail["masked_text"]
            assert "maria.silva@exemplo.com.br" not in detail["masked_text"]
            assert "99876-5432" not in detail["masked_text"]
            assert "[CPF]" in detail["masked_text"]
            assert "[EMAIL]" in detail["masked_text"]
            assert "[TELEFONE]" in detail["masked_text"]
            assert raw_author not in detail["author_hash"]

    full_logs = "\n".join(record.getMessage() for record in caplog.records)
    assert raw_author not in full_logs
    assert "Mensagem confidencial exclusiva!" not in full_logs
    assert "123.456.789-00" not in full_logs
    assert "maria.silva@exemplo.com.br" not in full_logs


def test_rf08_not_found_and_health_and_db_error(tmp_path):
    """Valida HTTP 404 em ID inexistente (RF08), /health e HTTP 503 em falha de persistência (RF07)."""
    clf = FakeClassifier(score=0.10)
    client, repo = _build_client(tmp_path, clf)

    with client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        not_found = client.get("/moderate/00000000-0000-0000-0000-000000000000")
        assert not_found.status_code == 404

        # Simula erro de persistência no SQLite -> HTTP 503 controlado
        repo.save_moderation = MagicMock(side_effect=DatabaseError("Disco cheio simulado"))
        err_resp = client.post(
            "/moderate",
            json={
                "text": "Teste de falha controlada no banco.",
                "author_id": "u_db_err",
                "timestamp": _sample_timestamp(),
            },
        )
        assert err_resp.status_code == 503
