"""Focused tests for the shared image inference boundary."""

from pathlib import Path
import tempfile
import unittest

import cv2
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from inference import ModelSpec, compare_image, decode_image, predict_features
from scripts.build_resized_branches import direct
from scripts.predict_rf import HOG_CONFIG, extract_hog
from skimage.feature import hog


class InferenceTests(unittest.TestCase):
    def test_local_knn_and_kaggle_models_keep_their_training_interpolation(self):
        image = np.random.default_rng(42).integers(0, 256, (32, 48, 3), dtype=np.uint8)
        resized, _ = direct(image, 224)
        local_features = hog(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), **HOG_CONFIG).astype(np.float32)
        kaggle_features = extract_hog(image, "direct")[0]
        model = KNeighborsClassifier(n_neighbors=1).fit(
            np.stack([local_features, kaggle_features]), [1, 3]
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            joblib.dump(model, path)
            results = compare_image(image, {
                "KNN": ModelSpec(path, "direct", local_resize=True),
                "SVM": ModelSpec(path, "direct"),
            })
        self.assertEqual(results["KNN"].class_name, "knife")
        self.assertEqual(results["KNN"].score, 1.0)
        self.assertEqual(results["SVM"].class_name, "pistol")

    def test_knn_pipeline_maps_numeric_classes_to_object_names(self):
        model = make_pipeline(
            StandardScaler(), PCA(n_components=2), KNeighborsClassifier(n_neighbors=1)
        )
        model.fit([[0, 0, 0], [1, 1, 0], [10, 10, 1], [11, 11, 1]], [1, 1, 3, 3])
        result = predict_features(model, np.array([[0, 0, 0]]))
        self.assertEqual(result.class_name, "knife")
        self.assertTrue(result.is_probability)
        self.assertEqual(result.score, 1.0)
        self.assertEqual(dict(result.distribution), {"knife": 1.0, "pistol": 0.0})

    def test_string_class_labels_are_not_interpreted_as_indices(self):
        model = KNeighborsClassifier(n_neighbors=1).fit([[0], [5]], ["smartphone", "knife"])
        result = predict_features(model, np.array([[0]]))
        self.assertEqual(result.class_name, "smartphone")
        self.assertEqual(result.score, 1.0)

    def test_svm_prediction_is_authoritative_even_when_margin_ranking_differs(self):
        # An SVC's voting result can differ from the highest OVR margin.
        class VotingSVM:
            classes_ = np.array([0, 1, 3])

            def predict(self, features):
                return np.array([1])

            def decision_function(self, features):
                return np.array([[0.1, 1.8, 2.1]])

        result = predict_features(VotingSVM(), np.zeros((1, 3)))
        self.assertEqual(result.class_name, "knife")
        self.assertEqual(result.score, 1.8)
        self.assertFalse(result.is_probability)
        self.assertEqual(dict(result.distribution)["pistol"], 2.1)

    def test_invalid_image_uploads_are_rejected(self):
        for contents in [b"", b"not a real image"]:
            with self.subTest(contents=contents):
                with self.assertRaises(ValueError):
                    decode_image(contents)

    def test_missing_model_does_not_block_other_algorithms(self):
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        image[10:30, 20:60] = 255
        features = extract_hog(image, "padding")
        model = KNeighborsClassifier(n_neighbors=1).fit(features, [1])
        with tempfile.TemporaryDirectory() as folder:
            present = Path(folder) / "knn.joblib"
            missing = Path(folder) / "missing.joblib"
            joblib.dump(model, present)
            results = compare_image(
                image,
                {"SVM": ModelSpec(missing, "direct"), "KNN": ModelSpec(present, "padding")},
            )
        self.assertIsInstance(results["SVM"], str)
        self.assertIn("missing.joblib", results["SVM"])
        self.assertEqual(results["KNN"].class_name, "knife")

    def test_uploaded_png_keeps_bgr_colors_and_dimensions(self):
        image = np.full((12, 30, 3), [10, 40, 200], dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        np.testing.assert_array_equal(decode_image(encoded.tobytes()), image)


if __name__ == "__main__":
    unittest.main()
