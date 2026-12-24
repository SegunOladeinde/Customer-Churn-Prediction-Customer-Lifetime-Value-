"""Run from the project root: python -m unittest discover tests"""
import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from predict import prepare_input_data
from train_models import create_interaction_features


class TestFeatures(unittest.TestCase):
    def test_single_customer_features_match_training_pipeline(self):
        """Labels -> features must reproduce the processed data the models were built on."""
        test = pd.read_csv(ROOT / 'data/processed/test.csv')
        names = joblib.load(ROOT / 'models/scaler.pkl').feature_names_in_
        expected = create_interaction_features(test)[names]

        raw = test.copy()
        encoding = json.loads((ROOT / 'data/processed/encoding_mapping.json').read_text())
        for col, codes in encoding.items():
            raw[col] = test[col].map({code: label for label, code in codes.items()})

        built = pd.concat([prepare_input_data(c, names) for c in raw.to_dict('records')])
        np.testing.assert_allclose(built.to_numpy(float), expected.to_numpy(float))


class TestApp(unittest.TestCase):
    def test_all_tabs_render_and_predict(self):
        at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe), 3)

        next(s for s in at.selectbox if s.label == 'Phone Service').select('Yes')
        next(s for s in at.selectbox if s.label == 'Internet Service').select('Fiber optic')
        at.run()
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertFalse([e.value for e in at.error if 'Prediction' in e.value or 'validation' in e.value])
        self.assertIn('Ensemble Churn Probability', [m.label for m in at.metric])
        self.assertFalse([i.value for i in at.info if 'SHAP explanations are currently' in i.value])


if __name__ == '__main__':
    unittest.main()
