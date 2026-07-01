"""
Generate synthetic drugstore e-commerce data for training and demonstration.

Creates:
- Product catalog (80 products across 6 categories)
- User profiles (3 distinct personas + background users)
- Purchase/interaction history with realistic patterns
- Feature vectors ready for model training
"""
import json
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)
np.random.seed(42)

OUTPUT_DIR = Path(__file__).parent

# ─────────────────────────────────────────────────────────────────
# 1. PRODUCT CATALOG
# ─────────────────────────────────────────────────────────────────

PRODUCTS = [
    # Medications (category: medications)
    {"id": "med_001", "name": "Dipirona 500mg 20cp", "category": "medications", "subcategory": "pain_relief", "price": 8.90, "is_prescription": False, "brand": "Medley", "margin_tier": 2, "seasonal": "none"},
    {"id": "med_002", "name": "Ibuprofeno 400mg 20cp", "category": "medications", "subcategory": "pain_relief", "price": 12.50, "is_prescription": False, "brand": "EMS", "margin_tier": 2, "seasonal": "none"},
    {"id": "med_003", "name": "Amoxicilina 500mg 21cp", "category": "medications", "subcategory": "antibiotics", "price": 28.90, "is_prescription": True, "brand": "Medley", "margin_tier": 3, "seasonal": "none"},
    {"id": "med_004", "name": "Loratadina 10mg 12cp", "category": "medications", "subcategory": "allergy", "price": 15.90, "is_prescription": False, "brand": "EMS", "margin_tier": 2, "seasonal": "spring"},
    {"id": "med_005", "name": "Omeprazol 20mg 28cp", "category": "medications", "subcategory": "digestive", "price": 22.50, "is_prescription": False, "brand": "Medley", "margin_tier": 2, "seasonal": "none"},
    {"id": "med_006", "name": "Paracetamol 750mg 20cp", "category": "medications", "subcategory": "pain_relief", "price": 6.90, "is_prescription": False, "brand": "Genérico", "margin_tier": 1, "seasonal": "none"},
    {"id": "med_007", "name": "Dorflex 36cp", "category": "medications", "subcategory": "pain_relief", "price": 18.90, "is_prescription": False, "brand": "Sanofi", "margin_tier": 3, "seasonal": "none"},
    {"id": "med_008", "name": "Rivotril 2mg 30cp", "category": "medications", "subcategory": "psychiatric", "price": 45.00, "is_prescription": True, "brand": "Roche", "margin_tier": 3, "seasonal": "none"},
    {"id": "med_009", "name": "Antigripal Resfenol 20cp", "category": "medications", "subcategory": "cold_flu", "price": 14.90, "is_prescription": False, "brand": "Kley Hertz", "margin_tier": 2, "seasonal": "winter"},
    {"id": "med_010", "name": "Buscopan Composto 20cp", "category": "medications", "subcategory": "digestive", "price": 19.90, "is_prescription": False, "brand": "Boehringer", "margin_tier": 3, "seasonal": "none"},
    {"id": "med_011", "name": "Neosaldina 30cp", "category": "medications", "subcategory": "pain_relief", "price": 21.50, "is_prescription": False, "brand": "Takeda", "margin_tier": 3, "seasonal": "none"},
    {"id": "med_012", "name": "Allegra 120mg 10cp", "category": "medications", "subcategory": "allergy", "price": 42.90, "is_prescription": False, "brand": "Sanofi", "margin_tier": 3, "seasonal": "spring"},
    {"id": "med_013", "name": "Benegrip Multi 20cp", "category": "medications", "subcategory": "cold_flu", "price": 16.90, "is_prescription": False, "brand": "Hypera", "margin_tier": 2, "seasonal": "winter"},

    # Beauty & Skincare (category: beauty)
    {"id": "bty_001", "name": "Protetor Solar FPS50 200ml", "category": "beauty", "subcategory": "suncare", "price": 59.90, "is_prescription": False, "brand": "La Roche-Posay", "margin_tier": 3, "seasonal": "summer"},
    {"id": "bty_002", "name": "Hidratante Facial Antirrugas 50ml", "category": "beauty", "subcategory": "skincare", "price": 89.90, "is_prescription": False, "brand": "Vichy", "margin_tier": 3, "seasonal": "none"},
    {"id": "bty_003", "name": "Sérum Vitamina C 30ml", "category": "beauty", "subcategory": "skincare", "price": 79.90, "is_prescription": False, "brand": "La Roche-Posay", "margin_tier": 3, "seasonal": "none"},
    {"id": "bty_004", "name": "Água Micelar 400ml", "category": "beauty", "subcategory": "cleansing", "price": 45.90, "is_prescription": False, "brand": "Bioderma", "margin_tier": 3, "seasonal": "none"},
    {"id": "bty_005", "name": "Máscara de Cílios Volume", "category": "beauty", "subcategory": "makeup", "price": 65.90, "is_prescription": False, "brand": "Maybelline", "margin_tier": 3, "seasonal": "none"},
    {"id": "bty_006", "name": "Base Líquida FPS15", "category": "beauty", "subcategory": "makeup", "price": 49.90, "is_prescription": False, "brand": "L'Oréal", "margin_tier": 3, "seasonal": "none"},
    {"id": "bty_007", "name": "Creme Anti-Idade Noturno 50ml", "category": "beauty", "subcategory": "skincare", "price": 120.00, "is_prescription": False, "brand": "Vichy", "margin_tier": 3, "seasonal": "none"},
    {"id": "bty_008", "name": "Sabonete Facial Pele Oleosa 150g", "category": "beauty", "subcategory": "cleansing", "price": 35.90, "is_prescription": False, "brand": "Neutrogena", "margin_tier": 2, "seasonal": "none"},
    {"id": "bty_009", "name": "Protetor Labial FPS30", "category": "beauty", "subcategory": "suncare", "price": 22.90, "is_prescription": False, "brand": "Nivea", "margin_tier": 2, "seasonal": "summer"},
    {"id": "bty_010", "name": "Esfoliante Facial 100ml", "category": "beauty", "subcategory": "skincare", "price": 38.90, "is_prescription": False, "brand": "Neutrogena", "margin_tier": 2, "seasonal": "none"},
    {"id": "bty_011", "name": "Tônico Facial Calmante 200ml", "category": "beauty", "subcategory": "skincare", "price": 52.90, "is_prescription": False, "brand": "La Roche-Posay", "margin_tier": 3, "seasonal": "none"},
    {"id": "bty_012", "name": "Batom Matte Longa Duração", "category": "beauty", "subcategory": "makeup", "price": 34.90, "is_prescription": False, "brand": "Maybelline", "margin_tier": 3, "seasonal": "none"},
    {"id": "bty_013", "name": "Removedor de Maquiagem 200ml", "category": "beauty", "subcategory": "cleansing", "price": 29.90, "is_prescription": False, "brand": "Nivea", "margin_tier": 2, "seasonal": "none"},

    # Hygiene (category: hygiene)
    {"id": "hyg_001", "name": "Shampoo Anticaspa 400ml", "category": "hygiene", "subcategory": "hair", "price": 28.90, "is_prescription": False, "brand": "Head&Shoulders", "margin_tier": 2, "seasonal": "none"},
    {"id": "hyg_002", "name": "Condicionador Hidratação 400ml", "category": "hygiene", "subcategory": "hair", "price": 24.90, "is_prescription": False, "brand": "Pantene", "margin_tier": 2, "seasonal": "none"},
    {"id": "hyg_003", "name": "Desodorante Roll-On 50ml", "category": "hygiene", "subcategory": "deodorant", "price": 15.90, "is_prescription": False, "brand": "Dove", "margin_tier": 2, "seasonal": "summer"},
    {"id": "hyg_004", "name": "Creme Dental Sensibilidade 90g", "category": "hygiene", "subcategory": "oral", "price": 18.90, "is_prescription": False, "brand": "Sensodyne", "margin_tier": 2, "seasonal": "none"},
    {"id": "hyg_005", "name": "Enxaguante Bucal 500ml", "category": "hygiene", "subcategory": "oral", "price": 22.50, "is_prescription": False, "brand": "Listerine", "margin_tier": 2, "seasonal": "none"},
    {"id": "hyg_006", "name": "Sabonete Líquido Antibacteriano 250ml", "category": "hygiene", "subcategory": "body", "price": 12.90, "is_prescription": False, "brand": "Protex", "margin_tier": 2, "seasonal": "none"},
    {"id": "hyg_007", "name": "Fio Dental 100m", "category": "hygiene", "subcategory": "oral", "price": 14.90, "is_prescription": False, "brand": "Oral-B", "margin_tier": 2, "seasonal": "none"},
    {"id": "hyg_008", "name": "Hidratante Corporal 400ml", "category": "hygiene", "subcategory": "body", "price": 32.90, "is_prescription": False, "brand": "Nivea", "margin_tier": 2, "seasonal": "winter"},
    {"id": "hyg_009", "name": "Shampoo Cabelos Oleosos 400ml", "category": "hygiene", "subcategory": "hair", "price": 26.90, "is_prescription": False, "brand": "TRESemmé", "margin_tier": 2, "seasonal": "none"},
    {"id": "hyg_010", "name": "Máscara Capilar Reparação 300g", "category": "hygiene", "subcategory": "hair", "price": 35.90, "is_prescription": False, "brand": "Pantene", "margin_tier": 2, "seasonal": "none"},
    {"id": "hyg_011", "name": "Desodorante Aerosol 150ml", "category": "hygiene", "subcategory": "deodorant", "price": 18.90, "is_prescription": False, "brand": "Rexona", "margin_tier": 2, "seasonal": "summer"},
    {"id": "hyg_012", "name": "Sabonete em Barra Pack 6un", "category": "hygiene", "subcategory": "body", "price": 16.90, "is_prescription": False, "brand": "Dove", "margin_tier": 1, "seasonal": "none"},

    # Supplements & Vitamins (category: supplements)
    {"id": "sup_001", "name": "Vitamina D3 2000UI 60cp", "category": "supplements", "subcategory": "vitamins", "price": 35.90, "is_prescription": False, "brand": "Addera", "margin_tier": 3, "seasonal": "winter"},
    {"id": "sup_002", "name": "Ômega 3 1000mg 60cp", "category": "supplements", "subcategory": "essential_fatty", "price": 49.90, "is_prescription": False, "brand": "Vitafor", "margin_tier": 3, "seasonal": "none"},
    {"id": "sup_003", "name": "Whey Protein Isolado 900g", "category": "supplements", "subcategory": "protein", "price": 159.90, "is_prescription": False, "brand": "Growth", "margin_tier": 3, "seasonal": "none"},
    {"id": "sup_004", "name": "Creatina Monohidratada 300g", "category": "supplements", "subcategory": "performance", "price": 89.90, "is_prescription": False, "brand": "Integral Médica", "margin_tier": 3, "seasonal": "none"},
    {"id": "sup_005", "name": "Multivitamínico A-Z 60cp", "category": "supplements", "subcategory": "vitamins", "price": 42.90, "is_prescription": False, "brand": "Centrum", "margin_tier": 3, "seasonal": "none"},
    {"id": "sup_006", "name": "Colágeno Hidrolisado 300g", "category": "supplements", "subcategory": "collagen", "price": 65.90, "is_prescription": False, "brand": "Sanavita", "margin_tier": 3, "seasonal": "none"},
    {"id": "sup_007", "name": "Vitamina C 1000mg 30cp", "category": "supplements", "subcategory": "vitamins", "price": 18.90, "is_prescription": False, "brand": "Cebion", "margin_tier": 2, "seasonal": "winter"},
    {"id": "sup_008", "name": "Melatonina 3mg 60cp", "category": "supplements", "subcategory": "sleep", "price": 55.90, "is_prescription": False, "brand": "Vitafor", "margin_tier": 3, "seasonal": "none"},
    {"id": "sup_009", "name": "Probiótico 30cp", "category": "supplements", "subcategory": "gut_health", "price": 72.90, "is_prescription": False, "brand": "Floratil", "margin_tier": 3, "seasonal": "none"},
    {"id": "sup_010", "name": "BCAA 2400mg 100cp", "category": "supplements", "subcategory": "performance", "price": 45.90, "is_prescription": False, "brand": "Growth", "margin_tier": 3, "seasonal": "none"},
    {"id": "sup_011", "name": "Vitamina B12 1000mcg 30cp", "category": "supplements", "subcategory": "vitamins", "price": 29.90, "is_prescription": False, "brand": "Addera", "margin_tier": 3, "seasonal": "none"},
    {"id": "sup_012", "name": "Magnésio Quelato 60cp", "category": "supplements", "subcategory": "minerals", "price": 38.90, "is_prescription": False, "brand": "Vitafor", "margin_tier": 3, "seasonal": "none"},
    {"id": "sup_013", "name": "Glutamina 300g", "category": "supplements", "subcategory": "performance", "price": 79.90, "is_prescription": False, "brand": "Integral Médica", "margin_tier": 3, "seasonal": "none"},

    # Baby & Mother (category: baby)
    {"id": "bby_001", "name": "Fralda Premium RN 36un", "category": "baby", "subcategory": "diapers", "price": 39.90, "is_prescription": False, "brand": "Pampers", "margin_tier": 2, "seasonal": "none"},
    {"id": "bby_002", "name": "Pomada para Assaduras 120g", "category": "baby", "subcategory": "skincare", "price": 32.90, "is_prescription": False, "brand": "Hipoglós", "margin_tier": 2, "seasonal": "none"},
    {"id": "bby_003", "name": "Shampoo Baby 400ml", "category": "baby", "subcategory": "bath", "price": 22.90, "is_prescription": False, "brand": "Johnson's", "margin_tier": 2, "seasonal": "none"},
    {"id": "bby_004", "name": "Lenço Umedecido 96un", "category": "baby", "subcategory": "cleaning", "price": 18.90, "is_prescription": False, "brand": "Pampers", "margin_tier": 2, "seasonal": "none"},
    {"id": "bby_005", "name": "Fórmula Infantil 800g", "category": "baby", "subcategory": "nutrition", "price": 65.90, "is_prescription": False, "brand": "Nestlé", "margin_tier": 2, "seasonal": "none"},
    {"id": "bby_006", "name": "Vitamina D Infantil Gotas 10ml", "category": "baby", "subcategory": "vitamins", "price": 28.90, "is_prescription": False, "brand": "Addera", "margin_tier": 3, "seasonal": "none"},
    {"id": "bby_007", "name": "Termômetro Digital Infantil", "category": "baby", "subcategory": "health", "price": 42.90, "is_prescription": False, "brand": "G-Tech", "margin_tier": 2, "seasonal": "none"},
    {"id": "bby_008", "name": "Chupeta Ortodôntica 6-12m", "category": "baby", "subcategory": "accessories", "price": 25.90, "is_prescription": False, "brand": "MAM", "margin_tier": 2, "seasonal": "none"},

    # Personal Care / Wellness (category: wellness)
    {"id": "wel_001", "name": "Preservativo Pack 12un", "category": "wellness", "subcategory": "sexual_health", "price": 22.90, "is_prescription": False, "brand": "Jontex", "margin_tier": 2, "seasonal": "none"},
    {"id": "wel_002", "name": "Teste de Gravidez", "category": "wellness", "subcategory": "diagnostics", "price": 15.90, "is_prescription": False, "brand": "Confirme", "margin_tier": 2, "seasonal": "none"},
    {"id": "wel_003", "name": "Medidor de Pressão Digital", "category": "wellness", "subcategory": "devices", "price": 129.90, "is_prescription": False, "brand": "Omron", "margin_tier": 3, "seasonal": "none"},
    {"id": "wel_004", "name": "Termômetro Infravermelho", "category": "wellness", "subcategory": "devices", "price": 89.90, "is_prescription": False, "brand": "G-Tech", "margin_tier": 3, "seasonal": "none"},
    {"id": "wel_005", "name": "Álcool em Gel 500ml", "category": "wellness", "subcategory": "hygiene", "price": 12.90, "is_prescription": False, "brand": "Rexona", "margin_tier": 1, "seasonal": "none"},
    {"id": "wel_006", "name": "Máscara Descartável 50un", "category": "wellness", "subcategory": "protection", "price": 19.90, "is_prescription": False, "brand": "3M", "margin_tier": 1, "seasonal": "none"},
    {"id": "wel_007", "name": "Curativo Adesivo 40un", "category": "wellness", "subcategory": "first_aid", "price": 14.90, "is_prescription": False, "brand": "Band-Aid", "margin_tier": 2, "seasonal": "none"},
    {"id": "wel_008", "name": "Repelente Spray 200ml", "category": "wellness", "subcategory": "protection", "price": 32.90, "is_prescription": False, "brand": "OFF!", "margin_tier": 2, "seasonal": "summer"},
]

# Add computed fields
for i, p in enumerate(PRODUCTS):
    p["product_index"] = i
    p["popularity_score"] = round(random.uniform(0.3, 1.0), 2)
    p["avg_rating"] = round(random.uniform(3.5, 5.0), 1)
    p["review_count"] = random.randint(10, 500)
    p["in_stock"] = True


# ─────────────────────────────────────────────────────────────────
# 2. USER PROFILES (3 main personas + 20 background users)
# ─────────────────────────────────────────────────────────────────

MAIN_USERS = [
    {
        "user_id": "user_carlos_fitness",
        "name": "Carlos Silva",
        "age": 28,
        "gender": "M",
        "persona": "fitness_health",
        "description": "Jovem esportista, foco em suplementação e performance",
        "preferred_categories": ["supplements", "wellness"],
        "avg_order_value": 120.0,
        "purchase_frequency_days": 21,
        "brand_loyalty": 0.8,
        "price_sensitivity": 0.3,  # Low = willing to pay more
    },
    {
        "user_id": "user_ana_beauty",
        "name": "Ana Oliveira",
        "age": 34,
        "gender": "F",
        "persona": "beauty_skincare",
        "description": "Profissional focada em skincare e beleza premium",
        "preferred_categories": ["beauty", "hygiene"],
        "avg_order_value": 95.0,
        "purchase_frequency_days": 14,
        "brand_loyalty": 0.9,
        "price_sensitivity": 0.2,
    },
    {
        "user_id": "user_roberto_family",
        "name": "Roberto Mendes",
        "age": 42,
        "gender": "M",
        "persona": "family_medications",
        "description": "Pai de família, compras práticas de medicamentos e baby",
        "preferred_categories": ["medications", "baby", "hygiene"],
        "avg_order_value": 65.0,
        "purchase_frequency_days": 10,
        "brand_loyalty": 0.5,
        "price_sensitivity": 0.7,  # High = price conscious
    },
]

# Background users for training diversity
BACKGROUND_USERS = []
for i in range(20):
    cats = random.sample(["medications", "beauty", "hygiene", "supplements", "baby", "wellness"], k=2)
    BACKGROUND_USERS.append({
        "user_id": f"user_bg_{i:03d}",
        "name": f"User {i}",
        "age": random.randint(20, 60),
        "gender": random.choice(["M", "F"]),
        "persona": "general",
        "description": "Background user",
        "preferred_categories": cats,
        "avg_order_value": round(random.uniform(30, 150), 2),
        "purchase_frequency_days": random.randint(7, 30),
        "brand_loyalty": round(random.uniform(0.3, 0.9), 2),
        "price_sensitivity": round(random.uniform(0.2, 0.8), 2),
    })

ALL_USERS = MAIN_USERS + BACKGROUND_USERS


# ─────────────────────────────────────────────────────────────────
# 3. GENERATE INTERACTION HISTORY
# ─────────────────────────────────────────────────────────────────

def get_category_products(category):
    return [p for p in PRODUCTS if p["category"] == category]


def generate_user_interactions(user, start_date, end_date):
    """Generate realistic purchase history for a user based on their persona."""
    interactions = []
    current_date = start_date

    preferred_products = []
    for cat in user["preferred_categories"]:
        preferred_products.extend(get_category_products(cat))

    # Also occasionally buy from other categories
    other_products = [p for p in PRODUCTS if p["category"] not in user["preferred_categories"]]

    while current_date < end_date:
        # Decide number of items in this order
        num_items = random.choices([1, 2, 3, 4, 5], weights=[0.2, 0.3, 0.25, 0.15, 0.1])[0]

        order_products = []
        for _ in range(num_items):
            # 80% from preferred categories, 20% from others
            if random.random() < 0.8 and preferred_products:
                product = random.choice(preferred_products)
            else:
                product = random.choice(other_products)
            order_products.append(product)

        # Generate interactions for this order
        for product in order_products:
            # Multiple event types: view -> add_to_cart -> purchase
            event_time = current_date + timedelta(hours=random.randint(8, 22), minutes=random.randint(0, 59))

            # View (always)
            interactions.append({
                "user_id": user["user_id"],
                "product_id": product["id"],
                "event_type": "view",
                "event_date": event_time.strftime("%Y-%m-%d %H:%M:%S"),
                "product_category": product["category"],
            })

            # Add to cart (70% chance)
            if random.random() < 0.7:
                interactions.append({
                    "user_id": user["user_id"],
                    "product_id": product["id"],
                    "event_type": "add_to_cart",
                    "event_date": (event_time + timedelta(minutes=random.randint(1, 15))).strftime("%Y-%m-%d %H:%M:%S"),
                    "product_category": product["category"],
                })

                # Purchase (85% of added to cart)
                if random.random() < 0.85:
                    interactions.append({
                        "user_id": user["user_id"],
                        "product_id": product["id"],
                        "event_type": "purchase",
                        "event_date": (event_time + timedelta(minutes=random.randint(15, 60))).strftime("%Y-%m-%d %H:%M:%S"),
                        "product_category": product["category"],
                    })

        # Also generate some "view only" events (browsing)
        num_views = random.randint(2, 8)
        for _ in range(num_views):
            product = random.choice(PRODUCTS)
            view_time = current_date + timedelta(hours=random.randint(8, 22), minutes=random.randint(0, 59))
            interactions.append({
                "user_id": user["user_id"],
                "product_id": product["id"],
                "event_type": "view",
                "event_date": view_time.strftime("%Y-%m-%d %H:%M:%S"),
                "product_category": product["category"],
            })

        # Next shopping session
        current_date += timedelta(days=user["purchase_frequency_days"] + random.randint(-3, 3))

    return interactions


def main():
    print("Generating synthetic drugstore data...")

    # Generate interactions for all users
    start_date = datetime(2025, 1, 1)
    end_date = datetime(2025, 12, 31)

    all_interactions = []
    for user in ALL_USERS:
        interactions = generate_user_interactions(user, start_date, end_date)
        all_interactions.extend(interactions)

    # Create DataFrames
    products_df = pd.DataFrame(PRODUCTS)
    users_df = pd.DataFrame(ALL_USERS)
    interactions_df = pd.DataFrame(all_interactions)

    # Sort by date
    interactions_df["event_date"] = pd.to_datetime(interactions_df["event_date"])
    interactions_df = interactions_df.sort_values("event_date").reset_index(drop=True)

    # Save to files
    products_df.to_csv(OUTPUT_DIR / "products.csv", index=False)
    users_df.to_json(OUTPUT_DIR / "users.json", orient="records", indent=2)
    interactions_df.to_csv(OUTPUT_DIR / "interactions.csv", index=False)

    # Also save as JSON for the frontend
    products_json = []
    for p in PRODUCTS:
        products_json.append({
            "id": p["id"],
            "name": p["name"],
            "category": p["category"],
            "subcategory": p["subcategory"],
            "price": p["price"],
            "brand": p["brand"],
            "is_prescription": p["is_prescription"],
            "avg_rating": p["avg_rating"],
            "review_count": p["review_count"],
            "in_stock": p["in_stock"],
            "image_url": f"/static/products/{p['id']}.jpg",
        })

    with open(OUTPUT_DIR / "products.json", "w") as f:
        json.dump(products_json, f, indent=2, ensure_ascii=False)

    users_frontend = []
    for u in MAIN_USERS:
        users_frontend.append({
            "user_id": u["user_id"],
            "name": u["name"],
            "persona": u["persona"],
            "description": u["description"],
        })
    with open(OUTPUT_DIR / "users_frontend.json", "w") as f:
        json.dump(users_frontend, f, indent=2, ensure_ascii=False)

    # Stats
    print(f"  Products: {len(PRODUCTS)}")
    print(f"  Users: {len(ALL_USERS)} ({len(MAIN_USERS)} main + {len(BACKGROUND_USERS)} background)")
    print(f"  Interactions: {len(interactions_df)}")
    print(f"  Date range: {interactions_df['event_date'].min()} to {interactions_df['event_date'].max()}")
    print(f"  Purchases: {len(interactions_df[interactions_df['event_type'] == 'purchase'])}")
    print(f"\nFiles saved to: {OUTPUT_DIR}")

    # Print per-user stats
    print("\nPer-user purchase counts:")
    purchases = interactions_df[interactions_df["event_type"] == "purchase"]
    for user in MAIN_USERS:
        user_purchases = purchases[purchases["user_id"] == user["user_id"]]
        top_cats = user_purchases["product_category"].value_counts().head(3)
        print(f"  {user['name']} ({user['user_id']}): {len(user_purchases)} purchases")
        print(f"    Top categories: {dict(top_cats)}")


if __name__ == "__main__":
    main()
