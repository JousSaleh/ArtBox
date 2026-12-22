"""Tests for the Pastel rule in feature_extraction.py."""
import unittest

from feature_extraction import apply_pastel_rule


def probe_item(medium="Watercolor"):
    return {"medium": medium, "medium_confidence": 0.57,
            "medium_alternative": "Oil", "medium_alternative_confidence": 0.38}


class PastelRuleTest(unittest.TestCase):
    def test_sure_pastel_replaces_probe(self):
        item = probe_item()
        apply_pastel_rule(item, {"Pastel": 0.95})
        self.assertEqual(item, {"medium": "Pastel", "medium_confidence": 0.95,
                                "medium_alternative": "Watercolor", "medium_alternative_confidence": 0.57})

    def test_unsure_pastel_keeps_probe(self):
        item = probe_item()
        apply_pastel_rule(item, {"Pastel": 0.89})
        self.assertEqual(item, probe_item())

    def test_probe_pastel_is_unchanged(self):
        item = probe_item("Pastel")
        apply_pastel_rule(item, {"Pastel": 0.99})
        self.assertEqual(item, probe_item("Pastel"))


if __name__ == "__main__":
    unittest.main()
