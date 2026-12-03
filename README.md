# SmartCartAI | Interactive capstone demo

Build an editable grocery list using a budget, a calorie range, dietary preferences, or an editorial collection. The app uses invented prices, distances, availability, dietary tags and calorie estimates. It does not fetch live prices or verify ingredients. Do not use the app to make nutrition or allergy decisions.

## Run locally

Use Python 3.12. From this folder, run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run smartcartai_app.py
```

## Host on Streamlit Community Cloud

Unzip the package and upload the extracted contents to a GitHub repository you control. Keep the CSV, `planner.py`, `requirements.txt`, and `smartcartai_app.py` together at the repository root. Include `.streamlit/config.toml` for the theme.

At https://share.streamlit.io/, choose **Create app**, select that repository and branch, and set `smartcartai_app.py` as the main file. Choose sharing settings appropriate to your reviewers. Open the deployed app and build one list before sending the URL.

## Reviewer walkthrough

1. Build a **Budget** list with the default $60 limit.
2. Select **Calorie range**, then build with the default total list calorie range of 800–1,600.
3. Select **Dietary preferences** or **Monthly picks** to try narrower product choices.
4. Edit a quantity and observe the updated totals. Explore **Compare demo stores** to view one product across the fictional stores.

## Implementation

The planner selects integer quantities while enforcing the budget, category minimum, product count and optional calorie bounds. It ranks products using affordability and either overall popularity or non-negative matrix factorization scores for synthetic shopper profiles. Store comparison uses the least expensive eligible offer per product; the app does not optimize the number of store visits. The demo uses illustrative calories per list unit, not per package or person-day. The app is separate from the capstone's evaluation experiment.

After installing requirements, run planner tests with `python -m unittest -v`.
