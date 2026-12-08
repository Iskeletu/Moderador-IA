"""Pipeline reprodutível de avaliação do modelo em CPU, calibração de limiares e geração de métricas reais."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.config import get_settings
from app.moderator import ToxicityClassifier, apply_business_rules
from app.privacy import mask_pii, normalize_text

BASE_DIR = Path(__file__).resolve().parent
EVAL_CSV = BASE_DIR / "data" / "eval_dataset.csv"
GRAY_CSV = BASE_DIR / "data" / "gray_zone_samples.csv"
REPORT_JSON = BASE_DIR / "metrics_report.json"


def run_evaluation() -> None:
    settings = get_settings()
    if not EVAL_CSV.exists():
        raise FileNotFoundError(
            f"Dataset de avaliação não encontrado em {EVAL_CSV}. Execute primeiro: python -m evaluation.prepare_dataset"
        )

    eval_df = pd.read_csv(EVAL_CSV)
    gray_df = pd.read_csv(GRAY_CSV) if GRAY_CSV.exists() else pd.DataFrame()

    classifier = ToxicityClassifier(model_name=settings.MODEL_NAME)
    t_load_start = time.perf_counter()
    classifier.load()
    load_time_s = round(time.perf_counter() - t_load_start, 2)
    print(f"[INFO] Modelo '{settings.MODEL_NAME}' carregado em CPU em {load_time_s}s.")

    # Warmup para eliminar overhead inicial do PyTorch CPU nas métricas de latência
    for warmup_text in [
        "Solicito informações sobre o andamento do protocolo.",
        "Você é um idiota completamente inútil.",
    ]:
        classifier.predict(warmup_text)

    scores = []
    latencies_ms = []
    for text in eval_df["text"].tolist():
        norm = normalize_text(str(text))
        t0 = time.perf_counter()
        result = classifier.predict(norm)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        scores.append(result.risk_score)
        latencies_ms.append(elapsed_ms)

    eval_df["risk_score"] = scores
    eval_df["latency_ms"] = latencies_ms

    # Avalia também os casos da zona cinzenta (ambíguos)
    gray_scores = []
    if not gray_df.empty:
        for text in gray_df["text"].tolist():
            res = classifier.predict(normalize_text(str(text)))
            gray_scores.append(res.risk_score)
        gray_df["risk_score"] = gray_scores

    y_true = eval_df["label"].to_numpy()
    y_scores = eval_df["risk_score"].to_numpy()

    # 1. Calibração binária (ponto de corte ótimo para Macro-F1)
    best_binary_t = 0.50
    best_binary_f1 = -1.0
    binary_curve = []
    for t in np.arange(0.10, 0.91, 0.05):
        t_round = round(float(t), 2)
        y_pred_t = (y_scores >= t_round).astype(int)
        mf1 = float(f1_score(y_true, y_pred_t, average="macro", zero_division=0))
        binary_curve.append({"threshold": t_round, "macro_f1": round(mf1, 4)})
        if mf1 > best_binary_f1:
            best_binary_f1 = mf1
            best_binary_t = t_round

    # Métricas binárias oficiais no ponto de corte padrão 0.50 e no ponto ótimo
    y_pred_050 = (y_scores >= 0.50).astype(int)
    cm_050 = confusion_matrix(y_true, y_pred_050).tolist()
    binary_metrics_050 = {
        "threshold": 0.50,
        "macro_f1": round(float(f1_score(y_true, y_pred_050, average="macro", zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred_050, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred_050, average="macro", zero_division=0)), 4),
        "precision_toxic": round(float(precision_score(y_true, y_pred_050, pos_label=1, zero_division=0)), 4),
        "recall_toxic": round(float(recall_score(y_true, y_pred_050, pos_label=1, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred_050)), 4),
        "confusion_matrix": {
            "labels": ["safe (0)", "toxic (1)"],
            "matrix": cm_050,
            "tn": int(cm_050[0][0]),
            "fp": int(cm_050[0][1]),
            "fn": int(cm_050[1][0]),
            "tp": int(cm_050[1][1]),
        },
    }

    # 2. Calibração empírica da Zona Cinzenta (THRESHOLD_LOW, THRESHOLD_HIGH)
    candidate_pairs = [
        (0.20, 0.80),
        (0.25, 0.75),
        (0.30, 0.70),
        (0.35, 0.65),
        (0.40, 0.60),
    ]
    calibration_results = []
    for low, high in candidate_pairs:
        decisions = [apply_business_rules(s, low, high)[0].value for s in y_scores]
        auto_idx = [i for i, d in enumerate(decisions) if d in ("APPROVE", "BLOCK")]
        review_count = sum(1 for d in decisions if d == "REVIEW")

        auto_y_true = [int(y_true[i]) for i in auto_idx]
        auto_y_pred = [1 if decisions[i] == "BLOCK" else 0 for i in auto_idx]
        auto_macro_f1 = (
            round(float(f1_score(auto_y_true, auto_y_pred, average="macro", zero_division=0)), 4)
            if auto_idx
            else 0.0
        )
        false_approvals = sum(1 for yt, yp in zip(auto_y_true, auto_y_pred) if yt == 1 and yp == 0)
        false_blocks = sum(1 for yt, yp in zip(auto_y_true, auto_y_pred) if yt == 0 and yp == 1)

        gray_review_count = (
            sum(1 for s in gray_scores if low < s < high)
            if gray_scores
            else 0
        )

        calibration_results.append(
            {
                "threshold_low": low,
                "threshold_high": high,
                "auto_decided_count": len(auto_idx),
                "auto_coverage_pct": round((len(auto_idx) / len(y_true)) * 100.0, 2),
                "review_count": review_count,
                "review_rate_pct": round((review_count / len(y_true)) * 100.0, 2),
                "auto_macro_f1": auto_macro_f1,
                "false_approvals": false_approvals,
                "false_blocks": false_blocks,
                "gray_zone_routed_to_review": gray_review_count,
                "gray_zone_total": len(gray_scores),
            }
        )

    # 3. Estatísticas reais de latência em CPU (RNF01)
    lat_arr = np.array(latencies_ms, dtype=float)
    latency_stats = {
        "hardware": "CPU (local baseline)",
        "samples": int(len(lat_arr)),
        "mean_ms": round(float(np.mean(lat_arr)), 2),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "min_ms": round(float(np.min(lat_arr)), 2),
        "max_ms": round(float(np.max(lat_arr)), 2),
        "target_p95_ms": 3000.0,
        "meets_p95_target": bool(np.percentile(lat_arr, 95) <= 3000.0),
    }

    # 4. Amostra dos casos da zona cinzenta com seus scores reais
    gray_examples = []
    if not gray_df.empty:
        for _, row in gray_df.iterrows():
            d, _, st, _ = apply_business_rules(
                float(row["risk_score"]),
                settings.THRESHOLD_LOW,
                settings.THRESHOLD_HIGH,
            )
            gray_examples.append(
                {
                    "sample_id": row["sample_id"],
                    "text": row["text"],
                    "risk_score": round(float(row["risk_score"]), 4),
                    "decision_default_thresholds": d.value,
                    "status": st.value,
                }
            )

    # 5. Verificação de LGPD nos textos avaliados
    pii_check_sample = "Contato: cidadao@gov.br, CPF 123.456.789-00, Tel (31) 99999-8888."
    pii_masked_example = mask_pii(pii_check_sample)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": settings.MODEL_NAME,
        "model_load_time_seconds": load_time_s,
        "active_thresholds": {
            "low": settings.THRESHOLD_LOW,
            "high": settings.THRESHOLD_HIGH,
        },
        "dataset_summary": {
            "total_labeled_samples": int(len(eval_df)),
            "safe_samples_falabr_dados_gov_br": int((eval_df["label"] == 0).sum()),
            "toxic_samples_pt_benchmark": int((eval_df["label"] == 1).sum()),
            "gray_zone_samples": int(len(gray_df)),
            "open_data_source": "Portal Brasileiro de Dados Abertos (dados.gov.br) — CGU Fala.BR Pedidos 2024",
            "open_data_url": "https://dadosabertos-download.cgu.gov.br/FalaBR/Arquivos_FalaBR_Filtrado/Arquivos_csv_2024.zip",
            "balancing_note": (
                "A base pública do Fala.BR é previamente filtrada pela CGU e contém majoritariamente "
                "manifestações institucionais não tóxicas (classe 0). Para avaliar precisão, recall e "
                "Macro-F1 sem falsear a base pública, foram combinadas 60 amostras reais anonimizadas "
                "do Fala.BR (classe 0) com 60 casos rotulados de toxicidade em português (classe 1), "
                "além de 15 casos ambíguos para análise da zona cinzenta."
            ),
        },
        "binary_metrics_at_050": binary_metrics_050,
        "best_binary_threshold": {
            "threshold": best_binary_t,
            "macro_f1": round(best_binary_f1, 4),
            "meets_rnf02_target_075": bool(binary_metrics_050["macro_f1"] >= 0.75),
        },
        "threshold_calibration_tri_class": calibration_results,
        "latency_cpu_ms": latency_stats,
        "lgpd_masking_verification": {
            "sample_input": pii_check_sample,
            "sample_masked": pii_masked_example,
        },
        "gray_zone_examples": gray_examples,
    }

    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Imprime resumo legível no terminal para evidências do relatório final
    print("\n" + "=" * 72)
    print("RELATÓRIO DE AVALIAÇÃO — AGENTE MODERADOR DE CONTEÚDO TEXTUAL (CPU)")
    print("=" * 72)
    print(f"Modelo: {settings.MODEL_NAME}")
    print(f"Amostra rotulada: {len(eval_df)} textos (60 reais Fala.BR/dados.gov.br + 60 tóxicos PT-BR)")
    print("-" * 72)
    print(f"[RNF02] Métricas Binárias (threshold=0.50):")
    print(f"  Macro-F1        : {binary_metrics_050['macro_f1']:.4f}  (Meta >= 0.75)")
    print(f"  Precisão (macro): {binary_metrics_050['precision_macro']:.4f}")
    print(f"  Recall (macro)  : {binary_metrics_050['recall_macro']:.4f}")
    print(f"  Acurácia        : {binary_metrics_050['accuracy']:.4f}")
    print(f"  Matriz Confusão : TN={cm_050[0][0]}, FP={cm_050[0][1]}, FN={cm_050[1][0]}, TP={cm_050[1][1]}")
    print(f"  Melhor corte binário empírico: t={best_binary_t:.2f} (Macro-F1={best_binary_f1:.4f})")
    print("-" * 72)
    print("[RNF01] Latência em CPU (ms):")
    print(
        f"  Média={latency_stats['mean_ms']} ms | p50={latency_stats['p50_ms']} ms | "
        f"p95={latency_stats['p95_ms']} ms | min={latency_stats['min_ms']} ms | max={latency_stats['max_ms']} ms"
    )
    print("-" * 72)
    print("[Calibração da Zona Cinzenta (THRESHOLD_LOW / THRESHOLD_HIGH)]")
    for row in calibration_results:
        print(
            f"  ({row['threshold_low']:.2f}, {row['threshold_high']:.2f}) -> "
            f"Auto-F1={row['auto_macro_f1']:.4f} | Auto={row['auto_coverage_pct']:5.1f}% | "
            f"HITL={row['review_rate_pct']:4.1f}% | FA={row['false_approvals']} | FB={row['false_blocks']} | "
            f"ZonaCinzenta->REVIEW={row['gray_zone_routed_to_review']}/{row['gray_zone_total']}"
        )
    print("-" * 72)
    print(f"Relatório completo salvo em: {REPORT_JSON}")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    run_evaluation()
