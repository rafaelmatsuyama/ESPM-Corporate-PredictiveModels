"""Gerador determinístico de dataset sintético B2B (Saúde Animal) para os Labs 01 e 02."""

from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path


def _weighted_choice(rng: random.Random, items: list[str], weights: list[float]) -> str:
    return rng.choices(items, weights=weights, k=1)[0]


def _poisson(rng: random.Random, lam: float) -> int:
    """Amostra Poisson via algoritmo de Knuth sem dependências externas."""
    import math

    l_val = math.exp(-lam)
    k = 0
    p = 1.0
    while p > l_val:
        k += 1
        p *= rng.random()
    return k - 1


def generate_msd_b2b_rows(seed: int = 42, n_rows: int = 1800) -> list[dict[str, object]]:
    """Gera base simulada de pedidos B2B veterinários com ruídos propositais para EDA."""
    rng = random.Random(seed)

    n_clients = 180
    client_ids = [f"CLI-{i:04d}" for i in range(1, n_clients + 1)]

    channels = [
        "Clínica Veterinária",
        "Pet Shop",
        "Hospital Veterinário",
        "Distribuidor Agro",
    ]
    channel_probs = [0.42, 0.28, 0.15, 0.15]
    regions = ["SP", "MG", "PR", "RS", "GO", "BA"]
    region_probs = [0.35, 0.18, 0.16, 0.13, 0.10, 0.08]

    products = {
        "Vacina Polivalente": 48.0,
        "Antiparasitário Oral": 62.0,
        "Antibiótico Injetável": 85.0,
        "Suplemento Nutricional": 39.0,
    }
    product_names = list(products.keys())
    product_probs = [0.34, 0.30, 0.20, 0.16]

    client_channel = {cid: _weighted_choice(rng, channels, channel_probs) for cid in client_ids}
    client_region = {cid: _weighted_choice(rng, regions, region_probs) for cid in client_ids}

    start_date = date(2025, 6, 1)
    end_date = date(2026, 11, 30)
    total_days = (end_date - start_date).days

    base_doses_map = {
        "Clínica Veterinária": 45,
        "Pet Shop": 35,
        "Hospital Veterinário": 90,
        "Distribuidor Agro": 320,
    }

    rows: list[dict[str, object]] = []
    for idx in range(n_rows):
        cid = rng.choice(client_ids)
        canal = client_channel[cid]
        regiao = client_region[cid]
        prod = _weighted_choice(rng, product_names, product_probs)
        dt = start_date + timedelta(days=rng.randint(0, total_days))

        seasonal_boost = 1.35 if dt.month in (8, 9, 10) else 1.0
        base_doses = base_doses_map[canal]

        qtd_doses = int(max(5, rng.gauss(base_doses * seasonal_boost, base_doses * 0.30)))
        preco_unit = round(products[prod] * rng.uniform(0.95, 1.08), 2)
        raw_desc = rng.gauss(0.08 if canal == "Distribuidor Agro" else 0.04, 0.025)
        desconto_pct = round(max(0.0, min(0.20, raw_desc)), 4)
        valor_total = round(qtd_doses * preco_unit * (1.0 - desconto_pct), 2)
        reclamacoes_90d = _poisson(rng, 0.25)

        demanda_prox_mes = int(max(0, round(qtd_doses * rng.uniform(0.85, 1.20) + rng.gauss(0, 10))))
        churn_prob = max(0.03, min(0.85, 0.08 + 0.18 * reclamacoes_90d - 0.02 * (desconto_pct * 10)))
        churn_90d = 1 if rng.random() < churn_prob else 0

        data_encerramento = (
            (dt + timedelta(days=rng.randint(15, 75))).strftime("%Y-%m-%d")
            if churn_90d == 1
            else ""
        )

        rows.append(
            {
                "pedido_id": f"PED-{10000 + idx}",
                "cliente_id": cid,
                "data_pedido": dt.strftime("%Y-%m-%d"),
                "canal": canal,
                "regiao": regiao,
                "categoria_produto": prod,
                "qtd_doses": qtd_doses,
                "preco_unitario": preco_unit,
                "desconto_pct": desconto_pct,
                "valor_total": valor_total,
                "reclamacoes_90d": reclamacoes_90d,
                "demanda_prox_mes": demanda_prox_mes,
                "churn_90d": churn_90d,
                "data_encerramento_conta": data_encerramento,
            }
        )

    # 1. Nulos (~5% em regiao, ~6% em desconto_pct)
    for i in rng.sample(range(len(rows)), k=int(0.05 * len(rows))):
        rows[i]["regiao"] = ""
    for i in rng.sample(range(len(rows)), k=int(0.06 * len(rows))):
        rows[i]["desconto_pct"] = ""

    # 2. Inconsistência textual em canal
    dirty_map = {
        "Clínica Veterinária": "clinica vet",
        "Pet Shop": "Pet-Shop",
        "Hospital Veterinário": "HOSPITAL VET",
        "Distribuidor Agro": "distribuidor agro",
    }
    for i in rng.sample(range(len(rows)), k=45):
        rows[i]["canal"] = dirty_map[str(rows[i]["canal"])]

    # 3. Outliers de erro de sistema vs. grandes pedidos legítimos
    outlier_pool = rng.sample(range(len(rows)), k=10)
    for i in outlier_pool[:6]:
        rows[i]["qtd_doses"] = -5
    for i in outlier_pool[6:]:
        rows[i]["qtd_doses"] = 99999

    # 4. Duplicatas de integração ERP (~2%)
    dup_rows = [dict(rows[i]) for i in rng.sample(range(len(rows)), k=36)]
    rows.extend(dup_rows)

    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera dataset sintético B2B para Labs 01 e 02.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "msd_pedidos_b2b.csv",
        help="Caminho de saída do CSV gerado.",
    )
    args = parser.parse_args()

    rows = generate_msd_b2b_rows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Dataset gerado em {args.output} ({len(rows)} linhas, {len(fieldnames)} colunas)")


if __name__ == "__main__":
    main()
