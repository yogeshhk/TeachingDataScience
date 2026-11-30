"""
classic-ml tests: spam classifier and house price predictor. Offline, CPU only (conftest.py puts the project on sys.path).
"""

import pytest
from classicml import SpamClassifier, HousePricePredictor, load_settings


class TestSpamClassifier:
    
    @pytest.fixture(scope="class")
    def trained_classifier(self):
        clf = SpamClassifier()
        clf.run()
        return clf

    def test_training_runs(self, trained_classifier):
        assert len(trained_classifier.results) == 4, "Should train 4 algorithms"

    def test_results_have_auc(self, trained_classifier):
        for name, result in trained_classifier.results.items():
            assert "auc" in result
            assert 0.5 <= result["auc"] <= 1.0, f"{name}: AUC must be between 0.5 and 1.0"

    def test_best_model_selected(self, trained_classifier):
        assert trained_classifier.best_model is not None
        assert trained_classifier.best_name != ""

    def test_spam_prediction(self, trained_classifier):
        spam_msg = "WIN a FREE prize call 08001234567 NOW unlimited cash reward"
        result = trained_classifier.predict(spam_msg)
        assert result["prediction"] in ["SPAM", "HAM"]
        assert isinstance(result["confidence"], float)

    def test_ham_prediction(self, trained_classifier):
        ham_msg = "Hey, are you free for lunch tomorrow?"
        result = trained_classifier.predict(ham_msg)
        assert result["prediction"] in ["SPAM", "HAM"]

    def test_auc_threshold(self, trained_classifier):
        """At least one algorithm should achieve AUC > 0.90 on this dataset."""
        max_auc = max(r["auc"] for r in trained_classifier.results.values())
        assert max_auc > 0.90, f"Best AUC {max_auc:.4f} is too low"

    def test_cv_f1_threshold(self, trained_classifier):
        """Cross-validated F1 should be reasonable for a 54-sample imbalanced dataset."""
        max_f1 = max(r["cv_f1_mean"] for r in trained_classifier.results.values())
        assert max_f1 > 0.55, f"Best CV F1 {max_f1:.4f} is too low"


class TestHousePricePredictor:

    @pytest.fixture(scope="class")
    def trained_predictor(self):
        pred = HousePricePredictor()
        pred.run()
        return pred

    def test_training_runs(self, trained_predictor):
        assert len(trained_predictor.models) == 2

    def test_r2_positive(self, trained_predictor):
        for name, data in trained_predictor.models.items():
            assert data["r2"] > 0.7, f"{name}: R² too low ({data['r2']:.4f})"

    def test_prediction_positive(self, trained_predictor):
        features = {
            "area_sqft": 1200, "bedrooms": 3, "bathrooms": 2,
            "age_years": 10, "distance_center_km": 5.0,
            "has_garage": 1, "has_garden": 1, "floor_level": 2
        }
        price = trained_predictor.predict(features)
        assert price > 0, "Price should be positive"
        assert price < 1000, "Price in Lakh should be reasonable"

    def test_larger_house_costs_more(self, trained_predictor):
        small = {"area_sqft": 600, "bedrooms": 2, "bathrooms": 1,
                 "age_years": 15, "distance_center_km": 10.0,
                 "has_garage": 0, "has_garden": 0, "floor_level": 1}
        large = {"area_sqft": 2500, "bedrooms": 5, "bathrooms": 3,
                 "age_years": 3, "distance_center_km": 2.0,
                 "has_garage": 1, "has_garden": 1, "floor_level": 0}
        small_price = trained_predictor.predict(small)
        large_price = trained_predictor.predict(large)
        assert large_price > small_price, "Larger/better house should cost more"

    def test_a_new_house_of_age_zero_can_be_priced(self, trained_predictor):
        """Age 0 fell outside the first age bin before, and the page's slider starts at 0."""
        new = {"area_sqft": 1000, "bedrooms": 2, "bathrooms": 2, "age_years": 0, "distance_center_km": 4.0,
               "has_garage": 0, "has_garden": 1, "floor_level": 1}
        assert trained_predictor.predict(new) > 0


def test_settings_come_from_config_yaml_and_fall_back(tmp_path):
    assert load_settings()["split"]["cv_folds"] >= 2
    cfg = tmp_path / "c.yaml"
    cfg.write_text("split:\n  test_size: 0.3\n", encoding="utf-8")
    s = load_settings(cfg)
    assert s["split"]["test_size"] == 0.3 and s["split"]["random_state"] == 42
    assert s["data"]["spam"].endswith("sms_spam.csv")


def test_summary_table_comes_from_the_run():
    clf = SpamClassifier()
    clf.run()
    table = clf.summary()
    assert list(table["Algorithm"]) == list(clf.results)
    assert table["AUC-ROC"].between(0, 1).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
