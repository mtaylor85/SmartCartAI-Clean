"""Synthetic catalog and constrained grocery planner."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.decomposition import NMF

DATA = Path(__file__).with_name("smartcartai_hypothetical_dataset.csv")
# Illustrative kcal per list unit; these are not branded product label values.
KCAL = {
    "Almonds": 165, "Apples": 95, "Bagels": 260, "Bananas": 105,
    "Beef Strips": 240, "Black Beans": 225, "Broccoli": 55, "Brown Rice": 215,
    "Carrots": 50, "Cheddar Cheese": 115, "Chicken Breast": 185, "Cod": 105,
    "Coffee": 5, "Cottage Cheese": 110, "Dinner Rolls": 100, "Frozen Berries": 80,
    "Frozen Corn": 120, "Frozen Peas": 125, "Frozen Pizza": 350, "Granola Bars": 180,
    "Greek Yogurt": 130, "Ground Turkey": 190, "Iced Tea": 85, "Milk": 120,
    "Oatmeal": 150, "Orange Juice": 110, "Oranges": 65, "Pasta": 210,
    "Popcorn": 100, "Pork Chops": 235, "Potato Chips": 155, "Potatoes": 160,
    "Salmon": 220, "Shrimp": 110, "Sparkling Water": 0, "Spinach": 30,
    "Tomatoes": 30, "Tortillas": 135, "Tuna": 130, "Whole Wheat Bread": 90,
}
VEGAN = set("Apples|Bananas|Black Beans|Broccoli|Brown Rice|Carrots|Coffee|Frozen Berries|Frozen Corn|Frozen Peas|Oatmeal|Orange Juice|Oranges|Potatoes|Sparkling Water|Spinach|Tomatoes".split("|"))
STORES = {"Neighborhood Market": (1.2, 1.08), "Valley Grocer": (3.4, 1.00), "Fresh Basket": (6.8, .93)}
PICKS = {
    "Pantry reset": ["Black Beans", "Brown Rice", "Oatmeal", "Carrots", "Apples", "Frozen Peas", "Tortillas", "Coffee"],
    "Fresh favorites": ["Apples", "Broccoli", "Oranges", "Spinach", "Tomatoes", "Bananas", "Chicken Breast", "Greek Yogurt"],
    "Quick weeknight meals": ["Pasta", "Tomatoes", "Black Beans", "Frozen Corn", "Tortillas", "Ground Turkey", "Spinach", "Frozen Berries"],
}


def load_catalog(path=DATA):
    data = pd.read_csv(path)
    cat = data.groupby(["product_name", "category"], as_index=False).agg(
        median=("price_per_unit", "median"), popularity=("quantity", "sum"),
        health=("health_label", lambda s: (s == "Healthy").mean()),
        sustainability=("sustainability_label", lambda s: (s == "Sustainable").mean()),
    )
    cat = cat.rename(columns={"product_name": "Product", "category": "Category"})
    cat["Calories per unit"] = cat.Product.map(KCAL).astype(int)
    cat["Vegan sample"] = cat.Product.isin(VEGAN)
    # These statuses are invented solely to demonstrate handling unknowns.
    cat["Peanut demo tag"] = np.where(cat.Product.eq("Granola Bars"), "Flagged",
        np.where(cat.Category.isin(["Bakery", "Snacks"]) | cat.Product.eq("Frozen Pizza"), "Unknown", "Not flagged"))
    return cat, data


def demo_profiles(history):
    matrix = history.pivot_table(index="user_id", columns="product_name", values="quantity",
        aggfunc="sum", fill_value=0)
    model = NMF(n_components=10, init="nndsvda", random_state=42, max_iter=1000,
                alpha_W=.01, alpha_H=.01, l1_ratio=.10)
    values = model.fit_transform(matrix) @ model.components_
    return pd.DataFrame(values, index=matrix.index, columns=matrix.columns)


def store_offers(catalog):
    frames = []
    for i, (store, (distance, factor)) in enumerate(STORES.items()):
        rows = catalog[["Product", "Category", "median"]].copy()
        thousands = rows.Product.map(lambda p: sum(map(ord, p)))
        rows["Store"] = store
        rows["Demo miles"] = distance
        rows["Price cents"] = (rows["median"] * factor * (1 + ((thousands + i * 3) % 9 - 4) / 100) * 100).round().astype(int)
        rows = rows.loc[(thousands + i * 5) % 17 != 0]
        frames.append(rows.drop(columns="median"))
    return pd.concat(frames, ignore_index=True)


def scale(s):
    span = s.max() - s.min()
    return (s - s.min()) / span if span else s * 0 + .5


def candidates(catalog, offers, *, stores, categories, vegan, peanuts, theme, profile, priority):
    available = offers.loc[offers.Store.isin(stores)].sort_values(["Price cents", "Demo miles", "Store"])
    items = catalog.merge(available.drop_duplicates("Product")[["Product", "Store", "Price cents"]], on="Product")
    items = items.loc[items.Category.isin(categories)].copy()
    if vegan:
        items = items.loc[items["Vegan sample"]].copy()
    if peanuts:
        items = items.loc[items["Peanut demo tag"].eq("Not flagged")].copy()
    if theme:
        items = items.loc[items.Product.isin(PICKS[theme])].copy()
    if items.empty:
        return items
    history = items.Product.map(profile) if profile is not None else items.popularity
    items["Score"] = .05 + .70 * scale(history) + .30 * (1 - scale(items["Price cents"]))
    if priority:
        items["Score"] += .35 * items.Category.eq(priority)
    return items.reset_index(drop=True)


def make_plan(items, *, budget_cents, max_items, units, min_categories, calorie_range=None):
    """Select integer quantities under hard budget, variety and optional calorie bounds."""
    if items.empty:
        return None, "No matching products. Try widening the store, category, or dietary filters."
    prices = items["Price cents"].to_numpy()
    kcal = items["Calories per unit"].to_numpy()
    cats = sorted(items.Category.unique())
    n, k = len(items), len(cats)
    if min_categories > min(k, max_items):
        return None, "Too few eligible categories. Lower minimum variety or broaden your filters."
    # Variables: quantity, product selected, category represented.
    rows, lo, hi = [], [], []

    def add(entries, lower=-np.inf, upper=np.inf):
        row = np.zeros(2*n+k)
        for index, value in entries:
            row[index] = value
        rows.append(row)
        lo.append(lower)
        hi.append(upper)

    add(enumerate(prices), upper=budget_cents)
    add(((n+i, 1) for i in range(n)), upper=max_items)
    add(((2*n+j, 1) for j in range(k)), lower=min_categories)
    if calorie_range is not None:
        add(enumerate(kcal), lower=calorie_range[0], upper=calorie_range[1])
    for i, category in enumerate(items.Category):
        j = cats.index(category)
        add([(i, 1), (n+i, -units)], upper=0)
        add([(i, 1), (n+i, -1)], lower=0)
        add([(n+i, 1), (2*n+j, -1)], upper=0)
    for j, category in enumerate(cats):
        add([(2*n+j, 1)] + [(n+i, -1) for i, c in enumerate(items.Category) if c == category], upper=0)
    objective = np.r_[prices * .000001, -items.Score.to_numpy(), np.full(k, -.05)]
    result = milp(objective, integrality=np.ones(2*n+k),
                  bounds=Bounds(np.zeros(2*n+k), np.r_[np.full(n, units), np.ones(n+k)]),
                  constraints=LinearConstraint(np.array(rows), lo, hi),
                  options={"time_limit": 4.0})
    if result.x is None or result.status not in (0, 1):
        if result.status == 2:
            return None, "No list meets these limits. Try a larger budget, fewer minimum categories, or a wider calorie range."
        return None, "The planner could not finish. Try simpler settings and run it again."
    solution = np.rint(result.x)
    activity = np.array(rows) @ solution
    if (activity < np.array(lo)-1e-7).any() or (activity > np.array(hi)+1e-7).any():
        return None, "No verified plan found. Try simpler settings."
    quantity = solution[:n].astype(int)
    if not quantity.any():
        return None, "No matching product fits the budget."
    plan = items[["Product", "Category", "Store", "Price cents", "Calories per unit"]].copy()
    plan["Quantity"] = quantity
    return plan.loc[plan.Quantity > 0].reset_index(drop=True), None
