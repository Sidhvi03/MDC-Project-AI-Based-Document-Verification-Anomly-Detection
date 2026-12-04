
import unittest
from unittest.mock import patch

import numpy as np

from app.ml.inference import MlEngine


class TestMatchSelection(unittest.TestCase):

    def setUp(self):
        self.engine = MlEngine(
            model=None,
            features=["I", "V", "D", "A", "P", "T"]
        )

        self.fields = {
            "invoice_no": "51109338",
            "seller": "Test Seller",
            "invoice_date": "2013-04-13",
            "total": 6204.19,
            "tax_amount": 564.02
        }

        self.fp = {
            "I": "51109338",
            "V": "test seller",
            "D": "2013-04-13",
            "A": 6204.19,
            "T": 564.02,
            "P": "abc"
        }

        self.original = {
            **self.fields,
            "id": 1,
            "fingerprint": self.fp.copy()
        }

        self.modified = {
            **self.fields,
            "id": 10,
            "total": 63204.19,
            "fingerprint": {
                **self.fp,
                "A": 63204.19
            }
        }

        self.duplicate_features = {
            "I": 1.0,
            "I_exact": 1.0,
            "V": 1.0,
            "D": 1.0,
            "D_exact": 1.0,
            "A": 1.0,
            "A_exact": 1.0,
            "T": 1.0,
            "T_exact": 1.0,
            "P": 1.0
        }

        self.modified_features = {
            **self.duplicate_features,
            "A": 0.10,
            "A_exact": 0.0,
            "P": 0.98
        }

    def analyse(self, history, features, probabilities):
        with patch(
            "app.ml.inference.pair_features",
            side_effect=features
        ), patch.object(
            self.engine,
            "_probabilities",
            return_value=np.array(probabilities)
        ):
            return self.engine.analyse(
                self.fields,
                self.fp,
                history
            )

    def test_duplicate_preferred_over_modified(self):
        result = self.analyse(
            [self.modified, self.original],
            [
                self.modified_features,
                self.duplicate_features
            ],
            [
                [0.0, 0.12, 0.88],
                [0.0, 1.0, 0.0]
            ]
        )

        self.assertEqual(result["decision"], "D")
        self.assertEqual(result["match_id"], 1)
        self.assertEqual(result["top_matches"][0]["id"], 1)

    def test_reverse_history_order(self):
        result = self.analyse(
            [self.original, self.modified],
            [
                self.duplicate_features,
                self.modified_features
            ],
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.12, 0.88]
            ]
        )

        self.assertEqual(result["decision"], "D")
        self.assertEqual(result["match_id"], 1)

    def test_modified_only_remains_modified(self):
        result = self.analyse(
            [self.modified],
            [self.modified_features],
            [[0.0, 0.12, 0.88]]
        )

        self.assertEqual(result["decision"], "M")
        self.assertEqual(result["match_id"], 10)

    def test_conflicting_duplicate_not_prioritized(self):
        result = self.analyse(
            [self.modified, self.original],
            [
                self.modified_features,
                self.duplicate_features
            ],
            [
                [0.01, 0.98, 0.01],
                [0.02, 0.97, 0.01]
            ]
        )

        self.assertEqual(result["decision"], "D")
        self.assertEqual(result["match_id"], 1)


if __name__ == "__main__":
    unittest.main()
