"""Streamlit entry point for the SmartCartAI capstone demo."""
import pandas as pd
import streamlit as st

from planner import PICKS, STORES, candidates, demo_profiles, load_catalog, make_plan, store_offers

st.set_page_config(page_title="SmartCartAI", page_icon="🛒", layout="wide")


@st.cache_data
def load_demo():
    catalog, history = load_catalog()
    return catalog, store_offers(catalog), history


@st.cache_data
def load_profiles(_history):
    return demo_profiles(_history)


def money(cents):
    return f"${cents / 100:,.2f}"


cat, offers, history = load_demo()
st.caption("SMARTCARTAI  /  CAPSTONE DEMO")
st.title("Plan your grocery trip")
st.write("Build a list around your budget, food preferences, or a calorie range. Compare sample stores and adjust the list before you export it.")
st.info("Demo data only. Store names, distances, prices, dietary tags and calorie estimates are illustrative. Do not use this app to make allergy or nutrition decisions.")

planner_tab, compare_tab, about_tab = st.tabs(["Build a list", "Compare demo stores", "About the demo"])

with planner_tab:
    mode = st.radio("What should guide your list?", ["Budget", "Calorie range", "Dietary preferences", "Monthly picks"], horizontal=True)
    with st.form("shopping_profile"):
        left, right = st.columns(2)
        with left:
            budget = st.number_input("Maximum budget ($)", min_value=1.0, max_value=1000.0, value=60.0, step=5.0)
            diet = st.selectbox("Eating pattern", ["Omnivore / no restriction", "Vegan demo products only"],
                                index=int(mode == "Dietary preferences"), key=f"diet-{mode}")
            peanuts = st.checkbox("Exclude flagged or unknown peanut tags (demo only)")
            categories = sorted(cat.Category.unique())
            chosen = st.multiselect("Grocery categories", categories, default=categories)
            priority = st.selectbox("Give a category extra weight", ["No preference", *categories])
            if mode == "Calorie range":
                calorie_range = st.slider("Total calories for the entire list", 0, 15000, (800, 1600), step=50,
                                          help="These are sample calories per list unit, not a daily or personal nutrition target.")
            else:
                calorie_range = None
            theme = st.selectbox("Editorial collection", list(PICKS)) if mode == "Monthly picks" else None
        with right:
            radius = st.slider("Maximum distance in fictional store map (mi)", 1.0, 10.0, 7.0, .1)
            store = st.selectbox("Price comparison preference", ["Compare all demo stores", *STORES])
            max_items = st.slider("Maximum distinct products", 1, 20, 10)
            min_categories = st.slider("Minimum categories to cover", 1, len(categories), 3)
            units = st.slider("Max quantity per product for the planner", 1, 6, 4 if mode == "Calorie range" else 1, key=f"units-{mode}")
            user_ids = sorted(history.user_id.unique())[:10]
            profile = st.selectbox("Rank products using", ["General popularity", *user_ids],
                                   format_func=lambda p: "General popularity" if p == "General popularity" else f"Sample shopper {p.split('_')[-1]}")
        submitted = st.form_submit_button("Build shopping list", type="primary")
    if submitted:
        stores = [s for s, (distance, _) in STORES.items() if distance <= radius and (s == store or store == "Compare all demo stores")]
        ability = load_profiles(history).loc[profile] if profile != "General popularity" else None
        items = candidates(cat, offers, stores=stores, categories=chosen, vegan=diet.startswith("Vegan"),
                           peanuts=peanuts, theme=theme, profile=ability, priority=None if priority == "No preference" else priority)
        plan, error = make_plan(items, budget_cents=round(budget*100), max_items=max_items, units=units,
                                min_categories=min_categories, calorie_range=calorie_range)
        st.session_state["result"] = (plan, error, round(budget*100), calorie_range, min_categories, mode, units)
        st.session_state["revision"] = st.session_state.get("revision", 0) + 1

    if "result" not in st.session_state:
        st.caption("Choose your preferences, then build your first list.")
    else:
        plan, error, cap, target, variety, plan_mode, unit_limit = st.session_state["result"]
        if error:
            st.warning(error)
        else:
            st.subheader("Your shopping list")
            st.caption(f"{plan_mode} plan · Set a quantity to 0 to remove that product. Submit the form again to reflect profile changes.")
            display = plan.drop(columns="Price cents").assign(**{"Unit price": plan["Price cents"] / 100})
            edited = st.data_editor(display, hide_index=True, key=f"plan_{st.session_state['revision']}",
                                   column_order=["Product", "Category", "Store", "Unit price", "Calories per unit", "Quantity"],
                                   disabled=["Product", "Category", "Store", "Unit price", "Calories per unit"],
                                   column_config={"Unit price": st.column_config.NumberColumn(format="$%.2f"),
                                                  "Quantity": st.column_config.NumberColumn(min_value=0, max_value=unit_limit, step=1, required=True)})
            qty = edited.Quantity.fillna(0).astype(int)
            active = edited.loc[qty > 0].copy()
            line = plan["Price cents"] * qty
            total, calories = int(line.sum()), int((plan["Calories per unit"] * qty).sum())
            coverage = active.Category.nunique()
            a, b, c, d = st.columns(4)
            a.metric("List total", money(total))
            b.metric("Budget remaining", money(cap-total))
            c.metric("Sample calories", f"{calories:,}")
            d.metric("Categories", str(coverage))
            alerts = []
            if total > cap:
                alerts.append("over budget")
            if target and not target[0] <= calories <= target[1]:
                alerts.append("outside the selected calorie range")
            if coverage < variety:
                alerts.append("below the minimum category count")
            if alerts:
                st.warning("This edited list is " + ", ".join(alerts) + ".")
            else:
                st.success("This list meets the selected planning limits.")
            active["Line total"] = line.loc[active.index] / 100
            active["Data status"] = "Synthetic demo only"
            st.download_button("Download list (CSV)", active.to_csv(index=False).encode("utf-8"),
                               "smartcartai_demo_shopping_list.csv", "text/csv", disabled=active.empty)

with compare_tab:
    st.subheader("Sample prices and availability")
    st.caption("These stores and distances describe a fictional neighborhood. This is not a live retailer search.")
    product = st.selectbox("Compare a product", sorted(cat.Product))
    rows = offers.loc[offers.Product.eq(product)].set_index("Store").reindex(STORES)
    prices = pd.DataFrame({
        "Demo store": list(STORES),
        "Sample distance": [f"{d:.1f} mi" for d, _ in STORES.values()],
        "Sample unit price": [money(p) if pd.notna(p) else "Unavailable" for p in rows["Price cents"]],
    })
    st.dataframe(prices, hide_index=True)
    details = cat.loc[cat.Product.eq(product)].iloc[0]
    st.write(f"**Sample catalog:** {details['Calories per unit']} kcal per demo unit · Vegan demo tag: "
             f"{'Yes' if details['Vegan sample'] else 'No'} · Peanut demo tag: {details['Peanut demo tag']}")

with about_tab:
    st.subheader("What this prototype demonstrates")
    st.write("The app scores eligible items by popularity or by a selected synthetic purchase profile. "
             "An optimization step then looks for a list that meets the budget, variety, and optional calorie limits. "
             "It uses the lowest sample price for each item among eligible stores, so one list can include multiple stores.")
    st.write("This interactive demo uses the same synthetic transaction file as the capstone experiment, but its planner "
             "has additional options and the demo does not reproduce the reported evaluation.")
    st.write("The catalog does not cover full nutrition labels or verified ingredients. Retail lookup, availability and "
             "distances are simulated, and editorial collections are fixed demonstration examples.")
