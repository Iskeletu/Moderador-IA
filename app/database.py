"""Camada de persistência SQLite embarcada para auditoria e fila HITL (RF06, RF07, RF08)."""

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


class DatabaseError(Exception):
    """Exceção controlada para falhas de persistência no SQLite."""


class ModerationRepository:
    """Repositório SQLite para decisões de moderação e revisões humanas."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        try:
            parent = Path(self.db_path).parent
            if str(parent) and str(parent) != ".":
                os.makedirs(parent, exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            return conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"Falha ao conectar ao SQLite: {exc}") from exc

    def init_db(self) -> None:
        """Cria a tabela de moderações e índices caso ainda não existam."""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS moderations (
                        moderation_id TEXT PRIMARY KEY,
                        author_hash TEXT NOT NULL,
                        masked_text TEXT NOT NULL,
                        risk_score REAL,
                        categories_json TEXT NOT NULL,
                        decision TEXT NOT NULL,
                        final_decision TEXT,
                        reason TEXT NOT NULL,
                        status TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        threshold_low REAL NOT NULL,
                        threshold_high REAL NOT NULL,
                        reviewer_id TEXT,
                        review_notes TEXT,
                        source_timestamp TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        reviewed_at TEXT,
                        latency_ms REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_moderations_status_created
                    ON moderations (status, created_at DESC)
                    """
                )
                conn.commit()
        except sqlite3.Error as exc:
            raise DatabaseError(f"Falha ao inicializar banco SQLite: {exc}") from exc

    def save_moderation(self, record: Dict[str, Any]) -> None:
        """Persiste um registro completo de moderação."""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO moderations (
                        moderation_id,
                        author_hash,
                        masked_text,
                        risk_score,
                        categories_json,
                        decision,
                        final_decision,
                        reason,
                        status,
                        model_version,
                        threshold_low,
                        threshold_high,
                        reviewer_id,
                        review_notes,
                        source_timestamp,
                        created_at,
                        reviewed_at,
                        latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["moderation_id"],
                        record["author_hash"],
                        record["masked_text"],
                        record["risk_score"],
                        json.dumps(record["categories"], ensure_ascii=False),
                        record["decision"],
                        record["final_decision"],
                        record["reason"],
                        record["status"],
                        record["model_version"],
                        record["threshold_low"],
                        record["threshold_high"],
                        record.get("reviewer_id"),
                        record.get("review_notes"),
                        record["source_timestamp"],
                        record["created_at"],
                        record.get("reviewed_at"),
                        record["latency_ms"],
                    ),
                )
                conn.commit()
        except sqlite3.Error as exc:
            raise DatabaseError(f"Falha ao persistir moderação: {exc}") from exc

    def get_moderation(self, moderation_id: str) -> Optional[Dict[str, Any]]:
        """Consulta uma moderação específica pelo seu UUID."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM moderations WHERE moderation_id = ?",
                    (moderation_id,),
                ).fetchone()
                return self._row_to_dict(row) if row else None
        except sqlite3.Error as exc:
            raise DatabaseError(f"Falha ao consultar moderação: {exc}") from exc

    def list_reviews(
        self,
        status: Optional[str] = "PENDING",
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Lista itens da fila HITL filtráveis por status (padrão: PENDING)."""
        try:
            with self._connect() as conn:
                if status is None:
                    rows = conn.execute(
                        """
                        SELECT * FROM moderations
                        WHERE decision = 'REVIEW'
                        ORDER BY created_at DESC
                        LIMIT ? OFFSET ?
                        """,
                        (limit, offset),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM moderations
                        WHERE status = ?
                        ORDER BY created_at DESC
                        LIMIT ? OFFSET ?
                        """,
                        (status, limit, offset),
                    ).fetchall()
                return [self._row_to_dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise DatabaseError(f"Falha ao listar revisões: {exc}") from exc

    def decide_review(
        self,
        moderation_id: str,
        final_decision: str,
        reviewer_id: str,
        review_notes: str,
        reviewed_at: str,
    ) -> Optional[Dict[str, Any]]:
        """Registra decisão humana para um item PENDING, atualizando status para REVIEWED."""
        try:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT * FROM moderations WHERE moderation_id = ?",
                    (moderation_id,),
                ).fetchone()
                if not existing:
                    return None
                if existing["status"] != "PENDING":
                    raise ValueError(
                        f"A moderação '{moderation_id}' não está pendente de revisão (status atual: {existing['status']})."
                    )
                conn.execute(
                    """
                    UPDATE moderations
                    SET final_decision = ?,
                        status = 'REVIEWED',
                        reviewer_id = ?,
                        review_notes = ?,
                        reviewed_at = ?
                    WHERE moderation_id = ?
                    """,
                    (
                        final_decision,
                        reviewer_id,
                        review_notes,
                        reviewed_at,
                        moderation_id,
                    ),
                )
                conn.commit()
                updated = conn.execute(
                    "SELECT * FROM moderations WHERE moderation_id = ?",
                    (moderation_id,),
                ).fetchone()
                return self._row_to_dict(updated) if updated else None
        except sqlite3.Error as exc:
            raise DatabaseError(f"Falha ao atualizar decisão humana: {exc}") from exc

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "moderation_id": row["moderation_id"],
            "author_hash": row["author_hash"],
            "masked_text": row["masked_text"],
            "risk_score": row["risk_score"],
            "categories": json.loads(row["categories_json"]),
            "decision": row["decision"],
            "final_decision": row["final_decision"],
            "reason": row["reason"],
            "status": row["status"],
            "model_version": row["model_version"],
            "thresholds_used": {
                "low": row["threshold_low"],
                "high": row["threshold_high"],
            },
            "reviewer_id": row["reviewer_id"],
            "review_notes": row["review_notes"],
            "source_timestamp": row["source_timestamp"],
            "created_at": row["created_at"],
            "reviewed_at": row["reviewed_at"],
            "latency_ms": row["latency_ms"],
        }
