"""Validação ponta-a-ponta do servidor Uvicorn real com modelo Hugging Face (CTU-01 a CTU-05)."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
PAYLOADS_PATH = BASE_DIR / "docs" / "ctu_payloads.json"
EVIDENCE_OUT = BASE_DIR / "docs" / "ctu_live_evidence.json"
PORT = 7860
BASE_URL = f"http://127.0.0.1:{PORT}"


def wait_for_health(timeout_s: int = 90) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(f"{BASE_URL}/health", timeout=5.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError("Servidor Uvicorn não respondeu em /health dentro do tempo limite.")


def main() -> None:
    payloads = json.loads(PAYLOADS_PATH.read_text(encoding="utf-8"))
    test_db = BASE_DIR / "data" / "live_ctu_test.db"
    if test_db.exists():
        test_db.unlink()

    env = os.environ.copy()
    env["DATABASE_PATH"] = str(test_db)
    env["PRELOAD_MODEL"] = "true"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(BASE_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        health = wait_for_health()
        assert health["status"] == "ok", f"Health inválido: {health}"
        assert health["model_loaded"] is True, f"Modelo não carregado: {health}"

        docs_resp = httpx.get(f"{BASE_URL}/docs", timeout=10.0)
        assert docs_resp.status_code == 200, f"Swagger /docs retornou {docs_resp.status_code}"

        # CTU-01: APPROVE, BLOCK, REVIEW
        r_approve = httpx.post(f"{BASE_URL}/moderate", json=payloads["CTU-01_APPROVE"]["payload"], timeout=30.0)
        assert r_approve.status_code == 200
        d_approve = r_approve.json()
        assert d_approve["decision"] == "APPROVE", f"Esperado APPROVE, obtido: {d_approve}"

        r_block = httpx.post(f"{BASE_URL}/moderate", json=payloads["CTU-01_BLOCK"]["payload"], timeout=30.0)
        assert r_block.status_code == 200
        d_block = r_block.json()
        assert d_block["decision"] == "BLOCK", f"Esperado BLOCK, obtido: {d_block}"

        r_review = httpx.post(f"{BASE_URL}/moderate", json=payloads["CTU-01_REVIEW"]["payload"], timeout=30.0)
        assert r_review.status_code == 200
        d_review = r_review.json()
        assert d_review["decision"] == "REVIEW", f"Esperado REVIEW, obtido: {d_review}"
        assert d_review["status"] == "PENDING"
        review_id = d_review["moderation_id"]

        # CTU-02: GET /moderate/{id} válido e inexistente (404)
        r_get_ok = httpx.get(f"{BASE_URL}/moderate/{review_id}", timeout=10.0)
        assert r_get_ok.status_code == 200
        r_get_404 = httpx.get(f"{BASE_URL}/moderate/00000000-0000-0000-0000-000000000000", timeout=10.0)
        assert r_get_404.status_code == 404

        # CTU-03: GET /reviews (fila HITL)
        r_reviews = httpx.get(f"{BASE_URL}/reviews", params={"status": "PENDING"}, timeout=10.0)
        assert r_reviews.status_code == 200
        d_reviews = r_reviews.json()
        assert d_reviews["total"] >= 1
        assert any(item["moderation_id"] == review_id for item in d_reviews["items"])

        # CTU-04: POST /reviews/{id}/decide + reconsulta
        r_decide = httpx.post(
            f"{BASE_URL}/reviews/{review_id}/decide",
            json=payloads["CTU-04_DECIDIR_REVISAO_HUMANA"]["payload"],
            timeout=10.0,
        )
        assert r_decide.status_code == 200
        d_decide = r_decide.json()
        assert d_decide["status"] == "REVIEWED"
        assert d_decide["final_decision"] == "APPROVE"

        r_after = httpx.get(f"{BASE_URL}/moderate/{review_id}", timeout=10.0)
        assert r_after.status_code == 200
        assert r_after.json()["status"] == "REVIEWED"
        assert r_after.json()["final_decision"] == "APPROVE"

        # CTU-05: Conferência do campo reason
        for label, obj in [("APPROVE", d_approve), ("BLOCK", d_block), ("REVIEW", d_review)]:
            assert isinstance(obj["reason"], str) and len(obj["reason"]) >= 30, f"Reason curto em {label}"

        evidence = {
            "health": health,
            "swagger_docs_status": docs_resp.status_code,
            "CTU-01_APPROVE": d_approve,
            "CTU-01_BLOCK": d_block,
            "CTU-01_REVIEW": d_review,
            "CTU-02_GET_VALID_STATUS": r_get_ok.status_code,
            "CTU-02_GET_404_STATUS": r_get_404.status_code,
            "CTU-03_REVIEWS_PENDING_TOTAL": d_reviews["total"],
            "CTU-04_DECIDE_RESPONSE": d_decide,
            "CTU-05_REASONS": {
                "APPROVE": d_approve["reason"],
                "BLOCK": d_block["reason"],
                "REVIEW": d_review["reason"],
            },
        }
        EVIDENCE_OUT.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[OK] Fluxo completo CTU-01 a CTU-05 validado com sucesso no servidor real!")
        print(f"  APPROVE -> score={d_approve['risk_score']} | reason={d_approve['reason']}")
        print(f"  BLOCK   -> score={d_block['risk_score']} | reason={d_block['reason']}")
        print(f"  REVIEW  -> score={d_review['risk_score']} | reason={d_review['reason']}")
        print(f"  HITL    -> moderation_id={review_id} -> status={d_decide['status']} | final_decision={d_decide['final_decision']}")
        print(f"  Evidência salva em: {EVIDENCE_OUT}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        if test_db.exists():
            test_db.unlink()


if __name__ == "__main__":
    main()
