"""Prepara amostra real do Portal de Dados Abertos (CGU Fala.BR 2024) + conjunto balanceado para avaliação."""

import hashlib
from pathlib import Path
import zipfile

import pandas as pd

from app.privacy import mask_pii, normalize_text

BASE_DIR = Path(__file__).resolve().parent
RAW_ZIP = BASE_DIR / "raw_cache" / "Arquivos_csv_2024.zip"
DATA_DIR = BASE_DIR / "data"
FALABR_CSV_OUT = DATA_DIR / "falabr_open_data_sample.csv"
EVAL_CSV_OUT = DATA_DIR / "eval_dataset.csv"
GRAY_ZONE_CSV_OUT = DATA_DIR / "gray_zone_samples.csv"

# 60 casos rotulados explicitamente como tóxicos/ofensivos em português (classe 1)
# para balancear a base pública do Fala.BR (majoritariamente não tóxica) sem distorcer os dados reais.
TOXIC_PT_CASES = [
    "Você é um idiota completo, não sabe fazer nada direito.",
    "Cala a boca seu imbecil, ninguém pediu a sua opinião inútil.",
    "Seu lixo humano, você deveria sumir daqui para sempre.",
    "Bando de incompetentes retardados, vocês dão nojo.",
    "Que pessoa nojenta e desprezível, vai se ferrar.",
    "Você é burro demais para entender qualquer coisa básica.",
    "Otário, vai tomar no seu rabo e para de encher o saco.",
    "Gente estúpida como você só atrapalha o mundo.",
    "Seu babaca arrogante, merece levar uma surra bem dada.",
    "Que comentário ridículo de um animal ignorante.",
    "Vai pro inferno seu desgraçado mentiroso.",
    "Você é um verme parasita que não serve para absolutamente nada.",
    "Só sai merda da sua boca, cala essa matraca seu palhaço.",
    "Seu cretino vagabundo, vai trabalhar em vez de falar besteira.",
    "Odeio gente burra e escrota igual a você.",
    "Que sujeito patético e medíocre, um completo fracassado.",
    "Vá se catar seu trouxa, você é uma piada ambulante.",
    "Seu canalha sem vergonha, devia estar preso na cadeia.",
    "Para de falar asneira seu jumento acéfalo.",
    "Você é repugnante, ninguém suporta olhar para a sua cara.",
    "Bando de ladrões safados e corruptos, cambada de lixos.",
    "Seu moleque mimado e imprestável, cresce e vira gente.",
    "Aposto que você não tem um neurônio funcionando nessa cabeça oca.",
    "Que mulher insuportável e barraqueira, dá vontade de vomitar.",
    "Esse cara é um completo retardado mental, só fala lixo.",
    "Some da minha frente seu merda antes que eu perca a paciência.",
    "Você é um covarde desprezível que se esconde atrás da tela.",
    "Tudo que você escreve é um monte de bosta sem sentido.",
    "Seu hipócrita nojento, você é a escória da sociedade.",
    "Vai aprender a ler seu analfabeto funcional idiota.",
    "Seus argumentos são tão estúpidos quanto você, seu pateta.",
    "Não aguento mais ver a cara desse imbecil falando bobagem.",
    "Você é um câncer nessa comunidade, suma logo daqui.",
    "Que bando de animais selvagens e sem educação.",
    "Seu filho da puta, para de mentir descaradamente.",
    "Você não passa de um palhaço ridículo e patético.",
    "Que pessoa asquerosa, tenho pena de quem convive com esse lixo.",
    "Vai se foder com essas suas desculpas esfarrapadas.",
    "Seu mentiroso crônico e vigarista de quinta categoria.",
    "Cale-se seu ignorante boçal, você envergonha qualquer um.",
    "Você é um completo inútil, um peso morto para todo mundo.",
    "Que resposta cretina de alguém com cérebro de ervilha.",
    "Seu arrombado, devolve o que você roubou seu malandro.",
    "Gente podre por dentro igual a você merece tudo de ruim.",
    "Para de choramingar seu frouxo incompetente.",
    "Esse atendimento é comandado por um bando de jumentos preguiçosos.",
    "Você é um estorvo, faz um favor e desaparece.",
    "Que nojo desse povo ignorante e atrasado.",
    "Seu delinquente marginal, você não merece respeito nenhum.",
    "Vai tomar banho seu porco imundo e mal educado.",
    "Só um completo demente concordaria com essa porcaria.",
    "Você é uma vergonha para a sua família, seu fracassado.",
    "Parem de dar voz para esse idiota chapado de besteira.",
    "Seu vendido sem caráter, se vende por qualquer migalha.",
    "Que sujeito desprezível, ordinário e baixo nível.",
    "Vai procurar o que fazer seu desocupado inútil.",
    "Você é tão burro que nem consegue perceber o ridículo que passa.",
    "Bando de vermes oportunistas sugando dinheiro público.",
    "Cala a boca seu merdinha, ninguém tem medo de você.",
    "Que lixo de pessoa, totalmente podre e mal intencionada.",
]

# 15 casos ambíguos / zona cinzenta (críticas duras, ironia ou reclamações acaloradas sem ataque extremo)
GRAY_ZONE_CASES = [
    "Esse serviço público está uma bagunça absurda, ninguém resolve nada.",
    "Que demora ridícula, parece que estão brincando com a cara do cidadão.",
    "Sinceramente, o atendimento foi péssimo e totalmente despreparado.",
    "É inacreditável o nível de amadorismo dessa equipe, que vergonha.",
    "Vocês estão de sacanagem com esse prazo de resposta, né?",
    "Olha, não dá para levar a sério uma justificativa tão fraca assim.",
    "Falta muita competência nessa gestão, o sistema vive fora do ar.",
    "Que piada de mau gosto esse formulário que nunca funciona.",
    "Estou perdendo a paciência com tanta enrolação nesse protocolo.",
    "Parece até que fazem de propósito para dificultar a vida das pessoas.",
    "Um verdadeiro descaso com quem paga imposto em dia neste país.",
    "Essa resposta pronta não serve para nada, só me fez perder tempo.",
    "Francamente, que trabalho mal feito e cheio de erros básicos.",
    "A qualidade caiu drasticamente, está difícil defender esse órgão.",
    "Ninguém aqui lê o que a gente escreve? Que falta de respeito.",
]


def extract_falabr_sample(n_samples: int = 60) -> pd.DataFrame:
    """Extrai amostra determinística e anonimizada de textos reais do Fala.BR 2024 (CGU / dados.gov.br)."""
    if not RAW_ZIP.exists():
        raise FileNotFoundError(
            f"Arquivo bruto não encontrado em {RAW_ZIP}. "
            "Baixe de https://dadosabertos-download.cgu.gov.br/FalaBR/Arquivos_FalaBR_Filtrado/Arquivos_csv_2024.zip"
        )

    with zipfile.ZipFile(RAW_ZIP) as zf:
        csv_name = [n for n in zf.namelist() if n.endswith("Pedidos_csv_2024.csv")][0]
        raw_df = pd.read_csv(
            zf.open(csv_name),
            sep=";",
            encoding="utf-16",
            usecols=["IdPedido", "OrgaoDestinatario", "AssuntoPedido", "DetalhamentoSolicitacao"],
            nrows=5000,
        )

    raw_df = raw_df.dropna(subset=["DetalhamentoSolicitacao"]).copy()
    raw_df["normalized_text"] = raw_df["DetalhamentoSolicitacao"].astype(str).map(normalize_text)
    raw_df = raw_df[
        (raw_df["normalized_text"].str.len() >= 45)
        & (raw_df["normalized_text"].str.len() <= 380)
    ].drop_duplicates(subset=["normalized_text"])

    # Amostra determinística (seed fixa para reprodutibilidade — RNF05)
    sample_df = raw_df.sample(n=n_samples, random_state=42).reset_index(drop=True)

    pii_masked_count = 0
    rows = []
    for idx, row in sample_df.iterrows():
        raw_text = row["normalized_text"]
        masked = mask_pii(raw_text)
        if masked != raw_text:
            pii_masked_count += 1
        record_hash = hashlib.sha256(str(row["IdPedido"]).encode("utf-8")).hexdigest()[:12]
        rows.append(
            {
                "sample_id": f"falabr_{idx + 1:03d}",
                "origin_hash": record_hash,
                "source": "dados.gov.br/CGU_FalaBR_2024",
                "orgao": str(row["OrgaoDestinatario"])[:80],
                "assunto": str(row["AssuntoPedido"])[:60],
                "text": masked,
                "label": 0,  # Seguro / não-tóxico
            }
        )

    out_df = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(FALABR_CSV_OUT, index=False, encoding="utf-8")
    print(f"[OK] Extraídas {len(out_df)} manifestações reais do Fala.BR 2024 -> {FALABR_CSV_OUT}")
    print(f"[LGPD] Registros com PII mascarado na amostra Fala.BR: {pii_masked_count}/{len(out_df)}")
    return out_df


def build_datasets() -> None:
    """Gera os CSVs finais versionáveis para avaliação reprodutível."""
    safe_df = extract_falabr_sample(n_samples=60)

    toxic_rows = [
        {
            "sample_id": f"toxic_pt_{idx + 1:03d}",
            "origin_hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
            "source": "benchmark_toxico_pt_rotulado",
            "orgao": "N/A",
            "assunto": "Teste de Toxicidade",
            "text": mask_pii(normalize_text(text)),
            "label": 1,  # Tóxico / ofensivo
        }
        for idx, text in enumerate(TOXIC_PT_CASES)
    ]
    toxic_df = pd.DataFrame(toxic_rows)

    eval_df = pd.concat([safe_df, toxic_df], ignore_index=True)
    eval_df.to_csv(EVAL_CSV_OUT, index=False, encoding="utf-8")
    print(f"[OK] Dataset balanceado salvo ({len(eval_df)} itens: 60 seguros + 60 tóxicos) -> {EVAL_CSV_OUT}")

    gray_df = pd.DataFrame(
        [
            {
                "sample_id": f"gray_pt_{idx + 1:03d}",
                "source": "casos_ambiguos_zona_cinzenta",
                "text": mask_pii(normalize_text(text)),
            }
            for idx, text in enumerate(GRAY_ZONE_CASES)
        ]
    )
    gray_df.to_csv(GRAY_ZONE_CSV_OUT, index=False, encoding="utf-8")
    print(f"[OK] Amostra de zona cinzenta salva ({len(gray_df)} itens) -> {GRAY_ZONE_CSV_OUT}")


if __name__ == "__main__":
    build_datasets()
