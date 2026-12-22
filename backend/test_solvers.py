"""Small smoke test for the shared similarity, CSP and GA implementations."""
import json
import math
import unittest
from pathlib import Path

import pandas as pd

import artbox_core as ac
import csp_solver
import ga_solver


class ArtBoxSolverSmokeTest(unittest.TestCase):
    def setUp(self):
        values = [
            ("Oil", "Nature", "Cool", "Realism"),
            ("Oil", "Nature", "Cool", "Impressionism"),
            ("Acrylic", "People", "Warm", "Abstract"),
            ("Acrylic", "People", "Warm", "Expressionism"),
            ("Watercolor", "Heritage", "Neutral", "Realism"),
            ("Watercolor", "Heritage", "Neutral", "Impressionism"),
            ("Pastel", "Architecture", "Cool", "Abstract"),
            ("Pastel", "Architecture", "Cool", "Expressionism"),
        ]
        self.df = pd.DataFrame([
            {"id": str(i), "image_file": f"art_{i}.jpg", "medium": m, "theme": t, "color": c, "style": s}
            for i, (m, t, c, s) in enumerate(values)
        ])
        self.S = ac.similarity_matrix(self.df)
        self.K = 4
        self.capacity = math.ceil(1.2 * len(self.df) / self.K)
        self.threshold = 0.25

    def test_similarity_is_symmetric(self):
        self.assertTrue((self.S == self.S.T).all())
        self.assertTrue((self.S.diagonal() == 1).all())

    def test_csp_returns_valid_assignment_on_smoke_data(self):
        result = csp_solver.csp_solve(self.S, self.K, self.capacity, self.threshold, seed=0, time_limit=5)
        self.assertEqual(result["status"], "solved")
        metrics = ac.evaluate(result["assign"], self.S, self.K, self.capacity, self.threshold)
        self.assertTrue(metrics["valid"])

    def test_ga_returns_assignment_on_smoke_data(self):
        result = ga_solver.ga_solve(
            self.S, self.K, self.capacity, self.threshold, seed=0, time_limit=5,
            pop_size=40, generations=30, moves_per_child=1.0, patience=10,
            crossover="one_point", crossover_rate=0.9, tournament_k=3, elite=2, penalty=1.0,
        )
        self.assertEqual(len(result["assign"]), len(self.df))
        metrics = ac.evaluate(result["assign"], self.S, self.K, self.capacity, self.threshold)
        self.assertTrue(metrics["returned"])

    def test_ga_params_file_matches_solver(self):
        params = json.loads((Path(__file__).resolve().parent / "ga_params.json").read_text(encoding="utf-8"))
        self.assertTrue(set(ga_solver.DEFAULTS) <= set(params))


if __name__ == "__main__":
    unittest.main()
