import unittest

from planner import PICKS, STORES, VEGAN, candidates, demo_profiles, load_catalog, make_plan, store_offers


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog, cls.history = load_catalog()
        cls.offers = store_offers(cls.catalog)

    def eligible(self, **updates):
        settings = dict(stores=list(STORES), categories=list(self.catalog.Category.unique()),
                        vegan=False, peanuts=False, theme=None, profile=None, priority=None)
        return candidates(self.catalog, self.offers, **(settings | updates))

    def solve(self, items, **updates):
        settings = dict(budget_cents=6000, max_items=10, units=1, min_categories=3)
        plan, error = make_plan(items, **(settings | updates))
        self.assertIsNone(error)
        self.assertLessEqual((plan["Price cents"] * plan.Quantity).sum(), 6000)
        self.assertLessEqual(len(plan), 10)
        self.assertGreaterEqual(plan.Category.nunique(), 3)
        return plan

    def test_default_budget(self):
        self.solve(self.eligible())

    def test_calories(self):
        plan = self.solve(self.eligible(), units=4, calorie_range=(800, 1600))
        calories = (plan["Calories per unit"] * plan.Quantity).sum()
        self.assertTrue(800 <= calories <= 1600)
        self.assertTrue(plan.Quantity.between(1, 4).all())

    def test_diet_and_unknown_peanuts(self):
        items = self.eligible(vegan=True, peanuts=True)
        self.assertTrue(set(items.Product) <= VEGAN)
        self.assertTrue(items["Peanut demo tag"].eq("Not flagged").all())
        self.solve(items)
        all_diet = self.eligible(peanuts=True)
        self.assertLess(len(all_diet), len(self.eligible()))
        self.assertNotIn("Granola Bars", set(all_diet.Product))

    def test_editorial_choices(self):
        for theme, choices in PICKS.items():
            with self.subTest(theme=theme):
                self.assertTrue(set(self.solve(self.eligible(theme=theme)).Product) <= set(choices))

    def test_store_restriction_and_lowest_offers(self):
        self.assertTrue(self.eligible(stores=["Valley Grocer"]).Store.eq("Valley Grocer").all())
        expected = self.offers.groupby("Product")["Price cents"].min()
        self.assertTrue(self.eligible().set_index("Product")["Price cents"].eq(expected).all())

    def test_infeasible_plan(self):
        for items, budget in [(self.eligible(), 100), (self.eligible(stores=[]), 6000)]:
            plan, message = make_plan(items, budget_cents=budget, max_items=10, units=1, min_categories=3)
            self.assertIsNone(plan)
            self.assertIsInstance(message, str)

    def test_synthetic_profile(self):
        profiles = demo_profiles(self.history)
        self.assertEqual(profiles.shape, (250, 40))
        items = self.eligible(profile=profiles.iloc[0])
        self.assertFalse(items.Score.equals(self.eligible().Score))
        self.solve(items)
