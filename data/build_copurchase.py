"""
Build co-purchase matrix from interaction data.
Products frequently bought together get high affinity scores.
"""
import json
import pandas as pd
import numpy as np
from collections import defaultdict
from pathlib import Path
from itertools import combinations

DATA_DIR = Path(__file__).parent


def build_copurchase_matrix():
    """Build product co-purchase affinity from order sessions."""
    interactions = pd.read_csv(DATA_DIR / "interactions.csv")
    purchases = interactions[interactions["event_type"] == "purchase"].copy()
    purchases["event_date"] = pd.to_datetime(purchases["event_date"])

    # Group purchases into "orders" (same user, same day)
    purchases["order_date"] = purchases["event_date"].dt.date
    orders = purchases.groupby(["user_id", "order_date"])["product_id"].apply(list).reset_index()

    # Count co-occurrences
    copurchase_counts = defaultdict(lambda: defaultdict(int))
    product_counts = defaultdict(int)

    for _, row in orders.iterrows():
        products = list(set(row["product_id"]))  # unique products per order
        for pid in products:
            product_counts[pid] += 1
        for a, b in combinations(products, 2):
            copurchase_counts[a][b] += 1
            copurchase_counts[b][a] += 1

    # Also add strong manual rules for obvious drugstore combos
    KNOWN_COMBOS = [
        ("bby_001", "bby_004", 15),  # Fralda + Lenço umedecido
        ("bby_001", "bby_002", 12),  # Fralda + Pomada assaduras
        ("bby_004", "bby_002", 10),  # Lenço + Pomada
        ("bby_001", "bby_003", 8),   # Fralda + Shampoo baby
        ("bby_003", "bby_004", 7),   # Shampoo baby + Lenço
        ("hyg_001", "hyg_002", 14),  # Shampoo + Condicionador
        ("hyg_009", "hyg_010", 12),  # Shampoo oleoso + Máscara capilar
        ("hyg_004", "hyg_005", 13),  # Creme dental + Enxaguante
        ("hyg_004", "hyg_007", 11),  # Creme dental + Fio dental
        ("hyg_005", "hyg_007", 9),   # Enxaguante + Fio dental
        ("bty_001", "bty_009", 10),  # Protetor solar + Protetor labial
        ("bty_004", "bty_008", 9),   # Água micelar + Sabonete facial
        ("bty_003", "bty_002", 11),  # Sérum vit C + Hidratante anti-rugas
        ("bty_005", "bty_006", 10),  # Máscara cílios + Base líquida
        ("bty_005", "bty_012", 8),   # Máscara cílios + Batom
        ("bty_006", "bty_012", 7),   # Base + Batom
        ("bty_004", "bty_013", 9),   # Água micelar + Removedor
        ("sup_003", "sup_004", 13),  # Whey + Creatina
        ("sup_003", "sup_010", 11),  # Whey + BCAA
        ("sup_004", "sup_010", 10),  # Creatina + BCAA
        ("sup_003", "sup_013", 9),   # Whey + Glutamina
        ("sup_001", "sup_002", 10),  # Vit D + Ômega 3
        ("sup_001", "sup_005", 8),   # Vit D + Multivitamínico
        ("sup_002", "sup_012", 7),   # Ômega 3 + Magnésio
        ("med_001", "med_006", 8),   # Dipirona + Paracetamol (pain combo)
        ("med_009", "med_013", 9),   # Resfenol + Benegrip (cold/flu combo)
        ("med_004", "med_012", 10),  # Loratadina + Allegra (allergy)
        ("med_005", "med_010", 7),   # Omeprazol + Buscopan (digestive)
        ("hyg_003", "hyg_011", 8),   # Deo roll-on + Deo aerosol
        ("hyg_006", "hyg_012", 6),   # Sabonete líquido + Sabonete barra
        ("bby_005", "bby_006", 7),   # Fórmula infantil + Vitamina D infantil
    ]

    for a, b, count in KNOWN_COMBOS:
        copurchase_counts[a][b] += count
        copurchase_counts[b][a] += count
        product_counts[a] += count
        product_counts[b] += count

    # Compute affinity scores (Jaccard-like: co_count / (count_a + count_b - co_count))
    copurchase_matrix = {}
    for product_a, related in copurchase_counts.items():
        scored_list = []
        for product_b, co_count in related.items():
            count_a = product_counts.get(product_a, 1)
            count_b = product_counts.get(product_b, 1)
            score = co_count / (count_a + count_b - co_count)
            scored_list.append({"product_id": product_b, "score": round(score, 4), "co_count": co_count})

        # Sort by score descending
        scored_list.sort(key=lambda x: x["score"], reverse=True)
        copurchase_matrix[product_a] = scored_list[:20]  # Keep top 20

    # Save
    with open(DATA_DIR / "copurchase_matrix.json", "w") as f:
        json.dump(copurchase_matrix, f, indent=2)

    print(f"Co-purchase matrix built: {len(copurchase_matrix)} products with associations")
    print(f"Total orders analyzed: {len(orders)}")

    # Show some examples
    examples = ["bby_001", "hyg_001", "sup_003", "bty_004"]
    with open(DATA_DIR / "products.json") as f:
        products = {p["id"]: p["name"] for p in json.load(f)}

    for pid in examples:
        if pid in copurchase_matrix:
            print(f"\n  {products.get(pid, pid)}:")
            for item in copurchase_matrix[pid][:5]:
                name = products.get(item["product_id"], item["product_id"])
                print(f"    → {name} (score: {item['score']}, co-purchases: {item['co_count']})")


if __name__ == "__main__":
    build_copurchase_matrix()
