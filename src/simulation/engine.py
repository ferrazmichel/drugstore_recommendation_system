"""
Simulation Engine for FarmaVida.

Generates realistic e-commerce interactions simulating daily traffic.
Each execution represents 1 "day" of activity.

Key features:
- Realistic user behavior patterns based on personas
- Gradual drift introduction (seasonal, popularity shifts, new user cohorts)
- Order grouping (users buy multiple items per session)
- New user onboarding over time
"""
import random
import uuid
import json
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple

import numpy as np
from sqlalchemy.orm import Session

from src.database.models import Product, User, Interaction, SessionLocal

logger = logging.getLogger(__name__)

# ── Drift patterns ──
# Simulates gradual changes in user behavior over time
DRIFT_SCENARIOS = {
    "seasonal_beauty": {
        "start_day": 15,
        "peak_day": 30,
        "category": "beauty",
        "boost_factor": 1.8,  # beauty products become 80% more popular
    },
    "fitness_trend": {
        "start_day": 25,
        "peak_day": 45,
        "category": "supplements",
        "boost_factor": 2.0,
    },
    "cold_season_meds": {
        "start_day": 40,
        "peak_day": 60,
        "category": "medications",
        "boost_factor": 1.5,
    },
    "new_user_cohort": {
        "start_day": 20,
        "description": "influx of younger users with different preferences",
        "age_range": (18, 25),
        "preferred": ["beauty", "supplements"],
    },
}

# Base interaction rates per persona per day
PERSONA_DAILY_RATES = {
    "fitness_health": {"views": (8, 15), "clicks": (3, 7), "purchases": (1, 3)},
    "beauty_skincare": {"views": (10, 20), "clicks": (5, 10), "purchases": (2, 4)},
    "family_medications": {"views": (5, 10), "clicks": (2, 5), "purchases": (1, 2)},
    "general": {"views": (3, 8), "clicks": (1, 4), "purchases": (0, 2)},
}

# Category preferences by persona (probability weights)
PERSONA_CATEGORY_WEIGHTS = {
    "fitness_health": {"medications": 0.10, "beauty": 0.05, "hygiene": 0.15, "supplements": 0.50, "baby": 0.02, "wellness": 0.18},
    "beauty_skincare": {"medications": 0.08, "beauty": 0.55, "hygiene": 0.20, "supplements": 0.07, "baby": 0.02, "wellness": 0.08},
    "family_medications": {"medications": 0.30, "beauty": 0.05, "hygiene": 0.15, "supplements": 0.10, "baby": 0.30, "wellness": 0.10},
    "general": {"medications": 0.20, "beauty": 0.15, "hygiene": 0.20, "supplements": 0.15, "baby": 0.10, "wellness": 0.20},
}


class SimulationEngine:
    """Generates one simulated day of e-commerce activity."""

    def __init__(self, db: Session):
        self.db = db
        self.products: List[Product] = []
        self.users: List[User] = []
        self._load_state()

    def _load_state(self):
        """Load current products and users from database."""
        self.products = self.db.query(Product).filter(Product.active == True).all()
        self.users = self.db.query(User).filter(User.active == True).all()
        self.products_by_category: Dict[str, List[Product]] = {}
        for p in self.products:
            self.products_by_category.setdefault(p.category, []).append(p)

    def get_current_sim_day(self) -> int:
        """Get the current simulation day (max sim_day in interactions + 1)."""
        result = self.db.query(Interaction.sim_day).order_by(
            Interaction.sim_day.desc()
        ).first()
        return (result[0] + 1) if result else 1

    def simulate_day(self, sim_day: Optional[int] = None) -> Dict:
        """
        Simulate one full day of e-commerce activity.
        Returns summary statistics.
        """
        if sim_day is None:
            sim_day = self.get_current_sim_day()

        logger.info(f"Simulating day {sim_day}...")
        stats = {
            "sim_day": sim_day,
            "new_users": 0,
            "total_interactions": 0,
            "views": 0,
            "clicks": 0,
            "purchases": 0,
            "ratings": 0,
            "orders": 0,
        }

        # Maybe add new users
        new_users = self._maybe_add_users(sim_day)
        stats["new_users"] = len(new_users)

        # Get drift adjustments for this day
        category_boosts = self._compute_drift_boosts(sim_day)

        # Determine active users for today (not all users shop every day)
        active_users = self._select_active_users(sim_day)

        # Generate interactions for each active user
        all_interactions = []
        for user in active_users:
            user_interactions = self._generate_user_day(user, sim_day, category_boosts)
            all_interactions.extend(user_interactions)

        # Bulk insert interactions
        self.db.bulk_save_objects(all_interactions)
        self.db.commit()

        # Count stats
        for i in all_interactions:
            stats["total_interactions"] += 1
            stats[i.interaction_type + "s" if i.interaction_type != "add_to_cart" else "clicks"] += 1
            if i.interaction_type == "rating":
                stats["ratings"] += 1

        stats["orders"] = len(set(i.order_id for i in all_interactions if i.order_id))

        logger.info(
            f"Day {sim_day} complete: {stats['total_interactions']} interactions, "
            f"{stats['new_users']} new users, {stats['orders']} orders"
        )
        return stats

    def _maybe_add_users(self, sim_day: int) -> List[User]:
        """Probabilistically add new users based on day and drift scenarios."""
        new_users = []

        # Base probability: 0-2 new users per day
        n_new = random.choices([0, 1, 2], weights=[0.4, 0.4, 0.2])[0]

        # New user cohort drift: more users after day 20
        cohort_drift = DRIFT_SCENARIOS.get("new_user_cohort", {})
        if sim_day >= cohort_drift.get("start_day", 999):
            n_new += random.choices([0, 1, 2], weights=[0.3, 0.4, 0.3])[0]

        for _ in range(n_new):
            user = self._create_new_user(sim_day)
            self.db.add(user)
            new_users.append(user)
            self.users.append(user)

        if new_users:
            self.db.commit()

        return new_users

    def _create_new_user(self, sim_day: int) -> User:
        """Create a new synthetic user."""
        user_id = f"user_sim_{sim_day}_{uuid.uuid4().hex[:6]}"

        # After day 20, new users tend to be younger
        cohort = DRIFT_SCENARIOS.get("new_user_cohort", {})
        if sim_day >= cohort.get("start_day", 999):
            age = random.randint(*cohort.get("age_range", (18, 25)))
            preferred = cohort.get("preferred", ["beauty", "supplements"])
            persona = random.choice(["beauty_skincare", "fitness_health", "general"])
        else:
            age = random.randint(22, 60)
            persona = random.choice(["fitness_health", "beauty_skincare", "family_medications", "general"])
            preferred = list(PERSONA_CATEGORY_WEIGHTS[persona].keys())[:3]

        gender = random.choice(["M", "F"])
        names_m = ["Lucas", "Pedro", "Gabriel", "Rafael", "Bruno", "Thiago", "Felipe", "Andre"]
        names_f = ["Julia", "Maria", "Larissa", "Beatriz", "Amanda", "Camila", "Fernanda", "Patricia"]
        name = random.choice(names_m if gender == "M" else names_f) + f" (Dia {sim_day})"

        # Generate feature vector (32-dim, similar structure to training)
        feature_vector = self._generate_user_features(persona, age, gender)

        return User(
            user_id=user_id,
            name=name,
            persona=persona,
            age=age,
            gender=gender,
            description=f"Usuário simulado dia {sim_day}, perfil {persona}",
            preferred_categories=preferred,
            feature_vector=feature_vector,
            created_at=datetime.utcnow(),
        )

    def _generate_user_features(self, persona: str, age: int, gender: str) -> List[float]:
        """Generate a 32-dim feature vector for a new user."""
        features = []

        # Activity metrics (3): will be low for new users
        features.extend([random.uniform(0.1, 0.3), random.uniform(0.0, 0.1), random.uniform(3.0, 5.0)])

        # Category affinity (6)
        weights = PERSONA_CATEGORY_WEIGHTS.get(persona, PERSONA_CATEGORY_WEIGHTS["general"])
        for cat in ["medications", "beauty", "hygiene", "supplements", "baby", "wellness"]:
            features.append(weights[cat] + random.uniform(-0.05, 0.05))

        # Recency features (4): high values = new user
        features.extend([random.uniform(0.8, 1.0)] * 4)

        # Purchase patterns (3)
        features.extend([random.uniform(0.0, 0.2), random.uniform(0.0, 0.1), random.uniform(1.0, 3.0)])

        # Persona one-hot (3)
        persona_map = {"fitness_health": [1, 0, 0], "beauty_skincare": [0, 1, 0], "family_medications": [0, 0, 1]}
        features.extend(persona_map.get(persona, [0.33, 0.33, 0.33]))

        # Demographics (4): age bucket + gender
        age_bucket = [0, 0, 0]
        if age < 30:
            age_bucket[0] = 1
        elif age < 45:
            age_bucket[1] = 1
        else:
            age_bucket[2] = 1
        features.extend(age_bucket)
        features.append(1.0 if gender == "M" else 0.0)

        # Behavioral signals (9): random for new users
        features.extend([random.uniform(0.0, 0.5) for _ in range(9)])

        return features[:32]

    def _compute_drift_boosts(self, sim_day: int) -> Dict[str, float]:
        """Compute category popularity boosts based on drift scenarios."""
        boosts = {}
        for scenario in DRIFT_SCENARIOS.values():
            if "category" not in scenario:
                continue
            start = scenario["start_day"]
            peak = scenario["peak_day"]
            cat = scenario["category"]
            factor = scenario["boost_factor"]

            if sim_day < start:
                boosts[cat] = 1.0
            elif sim_day < peak:
                # Linear ramp up
                progress = (sim_day - start) / (peak - start)
                boosts[cat] = 1.0 + (factor - 1.0) * progress
            else:
                # Gradual decay after peak
                decay = max(0, 1.0 - (sim_day - peak) * 0.02)
                boosts[cat] = 1.0 + (factor - 1.0) * decay

        return boosts

    def _select_active_users(self, sim_day: int) -> List[User]:
        """Select which users are active today (not everyone shops daily)."""
        active = []
        for user in self.users:
            # Base activity probability depends on persona
            if user.persona in ("beauty_skincare", "fitness_health"):
                prob = 0.6  # More engaged
            elif user.persona == "family_medications":
                prob = 0.4
            else:
                prob = 0.3

            # New users are more active in first few days
            days_since_join = sim_day - (getattr(user, '_join_day', 0) or 0)
            if days_since_join < 5:
                prob = min(0.9, prob + 0.3)

            if random.random() < prob:
                active.append(user)

        return active

    def _generate_user_day(
        self, user: User, sim_day: int, category_boosts: Dict[str, float]
    ) -> List[Interaction]:
        """Generate all interactions for one user for one day."""
        interactions = []
        persona = user.persona or "general"
        rates = PERSONA_DAILY_RATES.get(persona, PERSONA_DAILY_RATES["general"])

        # Determine interaction counts for today
        n_views = random.randint(*rates["views"])
        n_clicks = random.randint(*rates["clicks"])
        n_purchases = random.randint(*rates["purchases"])

        # Get weighted product selection based on persona + drift
        category_weights = dict(PERSONA_CATEGORY_WEIGHTS.get(persona, PERSONA_CATEGORY_WEIGHTS["general"]))
        for cat, boost in category_boosts.items():
            if cat in category_weights:
                category_weights[cat] *= boost

        # Normalize weights
        total = sum(category_weights.values())
        category_weights = {k: v / total for k, v in category_weights.items()}

        session_id = f"sess_{user.user_id}_{sim_day}_{uuid.uuid4().hex[:4]}"
        base_time = datetime.utcnow()

        # Generate views
        viewed_products = []
        for i in range(n_views):
            product = self._select_product(category_weights)
            if not product:
                continue
            viewed_products.append(product)
            interactions.append(Interaction(
                user_id=user.user_id,
                product_id=product.id,
                interaction_type="view",
                timestamp=base_time + timedelta(minutes=i * random.randint(2, 15)),
                session_id=session_id,
                sim_day=sim_day,
            ))

        # Generate clicks (subset of views)
        clicked_products = random.sample(viewed_products, min(n_clicks, len(viewed_products)))
        for i, product in enumerate(clicked_products):
            interactions.append(Interaction(
                user_id=user.user_id,
                product_id=product.id,
                interaction_type="click",
                timestamp=base_time + timedelta(minutes=30 + i * random.randint(3, 10)),
                session_id=session_id,
                sim_day=sim_day,
            ))

        # Generate purchases (subset of clicks, grouped as order)
        if n_purchases > 0 and clicked_products:
            purchased = random.sample(clicked_products, min(n_purchases, len(clicked_products)))
            order_id = f"order_{user.user_id}_{sim_day}_{uuid.uuid4().hex[:4]}"
            for product in purchased:
                interactions.append(Interaction(
                    user_id=user.user_id,
                    product_id=product.id,
                    interaction_type="purchase",
                    timestamp=base_time + timedelta(minutes=60 + random.randint(0, 30)),
                    session_id=session_id,
                    sim_day=sim_day,
                    order_id=order_id,
                ))

            # Sometimes rate purchased products
            if random.random() < 0.3:
                rated = random.choice(purchased)
                # Drift: newer users tend to rate lower (expectation gap)
                base_rating = 4.0 if sim_day < 30 else 3.5
                rating = min(5.0, max(1.0, base_rating + random.gauss(0, 0.8)))
                interactions.append(Interaction(
                    user_id=user.user_id,
                    product_id=rated.id,
                    interaction_type="rating",
                    rating=round(rating, 1),
                    timestamp=base_time + timedelta(minutes=120 + random.randint(0, 60)),
                    session_id=session_id,
                    sim_day=sim_day,
                ))

        return interactions

    def _select_product(self, category_weights: Dict[str, float]) -> Optional[Product]:
        """Select a product based on weighted category probabilities."""
        categories = list(category_weights.keys())
        weights = [category_weights[c] for c in categories]
        chosen_cat = random.choices(categories, weights=weights)[0]

        products_in_cat = self.products_by_category.get(chosen_cat, [])
        if not products_in_cat:
            return None

        # Weight by rating (popular products get more views)
        prod_weights = [p.avg_rating ** 2 for p in products_in_cat]
        return random.choices(products_in_cat, weights=prod_weights)[0]


def run_simulation_day(sim_day: Optional[int] = None) -> Dict:
    """Run one simulated day. Called by orchestrator every 15 minutes."""
    db = SessionLocal()
    try:
        engine = SimulationEngine(db)
        return engine.simulate_day(sim_day)
    finally:
        db.close()
