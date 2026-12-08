"""Camada de inferência Hugging Face (RF03), justificativa (RF04) e motor de regras/falha segura (RF05, RNF04)."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import logging
from typing import Dict, Optional, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.schemas import DecisionEnum, ModerationStatusEnum

logger = logging.getLogger(__name__)


@dataclass
class ClassificationResult:
    """Saída bruta do modelo de IA (separada das regras de negócio)."""

    risk_score: float
    categories: Dict[str, float]


@dataclass
class ModerationOutcome:
    """Resultado completo do motor de decisão (com suporte a contenção segura)."""

    decision: DecisionEnum
    final_decision: Optional[DecisionEnum]
    status: ModerationStatusEnum
    risk_score: Optional[float]
    categories: Dict[str, float]
    reason: str
    failed_safe: bool = False


class ToxicityClassifier:
    """Wrapper CPU-only para modelos de classificação de toxicidade no Hugging Face."""

    def __init__(self, model_name: str, max_length: int = 512) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self._tokenizer = None
        self._model = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Carrega tokenizer e modelo em CPU."""
        if self._loaded:
            return
        logger.info("Carregando modelo Hugging Face em CPU: model=%s", self.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(torch.device("cpu"))
        self._model.eval()
        self._loaded = True
        logger.info("Modelo carregado com sucesso: model=%s", self.model_name)

    def predict(self, normalized_text: str) -> ClassificationResult:
        """Executa inferência no texto normalizado e retorna score [0.0, 1.0] e categorias."""
        if not self._loaded:
            self.load()

        inputs = self._tokenizer(
            normalized_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        )

        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits[0]

        id2label = getattr(self._model.config, "id2label", None) or {}
        num_labels = logits.shape[-1]

        if num_labels == 1:
            prob = float(torch.sigmoid(logits[0]).item())
            label_name = str(id2label.get(0, "toxic"))
            categories = {label_name: round(prob, 4)}
            risk_score = prob
        else:
            problem_type = getattr(self._model.config, "problem_type", None)
            if problem_type == "multi_label_classification":
                probs = torch.sigmoid(logits).tolist()
            else:
                probs = torch.softmax(logits, dim=-1).tolist()

            categories = {
                str(id2label.get(idx, f"label_{idx}")): round(float(score), 4)
                for idx, score in enumerate(probs)
            }

            # Identifica a pontuação de toxicidade caso seja binário ou multilabel
            toxic_keys = [
                k for k in categories
                if any(tok in k.lower() for tok in ("toxic", "hate", "offens", "abus", "insult"))
                and "non" not in k.lower()
                and "not" not in k.lower()
            ]
            if toxic_keys:
                risk_score = max(categories[k] for k in toxic_keys)
            elif num_labels == 2:
                risk_score = float(probs[1])
            else:
                risk_score = max(float(p) for p in probs)

        risk_score = max(0.0, min(1.0, round(float(risk_score), 4)))
        return ClassificationResult(risk_score=risk_score, categories=categories)


def apply_business_rules(
    risk_score: float,
    threshold_low: float,
    threshold_high: float,
    categories: Optional[Dict[str, float]] = None,
) -> Tuple[DecisionEnum, Optional[DecisionEnum], ModerationStatusEnum, str]:
    """Separa a pontuação da IA da decisão de negócio e gera justificativa em português (RF04, RF05)."""
    score_pct = risk_score * 100.0
    low_pct = threshold_low * 100.0
    high_pct = threshold_high * 100.0

    top_category = ""
    if categories:
        best_label, best_val = max(categories.items(), key=lambda item: item[1])
        top_category = f" (indicador principal: {best_label}={best_val:.2f})"

    if risk_score <= threshold_low:
        reason = (
            f"Conteúdo considerado seguro e conforme as diretrizes "
            f"(score de risco {score_pct:.1f}%, abaixo ou igual ao limiar seguro de {low_pct:.1f}%)."
        )
        return (
            DecisionEnum.APPROVE,
            DecisionEnum.APPROVE,
            ModerationStatusEnum.AUTO_DECIDED,
            reason,
        )

    if risk_score >= threshold_high:
        reason = (
            f"Conteúdo bloqueado por indícios elevados de toxicidade ou linguagem ofensiva "
            f"(score de risco {score_pct:.1f}%, igual ou acima do limiar de bloqueio de {high_pct:.1f}%)"
            f"{top_category}."
        )
        return (
            DecisionEnum.BLOCK,
            DecisionEnum.BLOCK,
            ModerationStatusEnum.AUTO_DECIDED,
            reason,
        )

    reason = (
        f"Conteúdo na zona cinzenta/ambígua "
        f"(score de risco {score_pct:.1f}%, entre {low_pct:.1f}% e {high_pct:.1f}%). "
        f"Encaminhado para revisão humana (HITL) para evitar censura indevida ou liberação de risco."
    )
    return (
        DecisionEnum.REVIEW,
        None,
        ModerationStatusEnum.PENDING,
        reason,
    )


class ModerationService:
    """Orquestra inferência, timeout, regras de negócio e contenção segura (fail-safe)."""

    def __init__(
        self,
        classifier: ToxicityClassifier,
        threshold_low: float,
        threshold_high: float,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.classifier = classifier
        self.threshold_low = threshold_low
        self.threshold_high = threshold_high
        self.timeout_seconds = timeout_seconds
        self._executor = ThreadPoolExecutor(max_workers=2)

    def moderate(self, normalized_text: str) -> ModerationOutcome:
        """Classifica texto normalizado e aplica contenção segura em caso de falha ou timeout."""
        try:
            future = self._executor.submit(self.classifier.predict, normalized_text)
            result = future.result(timeout=self.timeout_seconds)
        except FuturesTimeoutError:
            logger.error(
                "Timeout na inferência do modelo após %.1fs; acionando contenção segura (REVIEW).",
                self.timeout_seconds,
            )
            return ModerationOutcome(
                decision=DecisionEnum.REVIEW,
                final_decision=None,
                status=ModerationStatusEnum.PENDING,
                risk_score=None,
                categories={},
                reason=(
                    "Tempo limite excedido na inferência do modelo de IA. "
                    "Por contenção segura (fail-safe), o conteúdo não foi aprovado automaticamente "
                    "e foi encaminhado para revisão humana."
                ),
                failed_safe=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Falha técnica na inferência do modelo (%s); acionando contenção segura (REVIEW).",
                type(exc).__name__,
            )
            return ModerationOutcome(
                decision=DecisionEnum.REVIEW,
                final_decision=None,
                status=ModerationStatusEnum.PENDING,
                risk_score=None,
                categories={},
                reason=(
                    "Falha técnica durante a análise pelo modelo de IA. "
                    "Por contenção segura (fail-safe), o conteúdo não foi aprovado automaticamente "
                    "e foi encaminhado para revisão humana."
                ),
                failed_safe=True,
            )

        decision, final_decision, status, reason = apply_business_rules(
            risk_score=result.risk_score,
            threshold_low=self.threshold_low,
            threshold_high=self.threshold_high,
            categories=result.categories,
        )
        return ModerationOutcome(
            decision=decision,
            final_decision=final_decision,
            status=status,
            risk_score=result.risk_score,
            categories=result.categories,
            reason=reason,
            failed_safe=False,
        )

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
