import sys
import unittest
import numpy as np
from MyKMeansClass import MyKMeans


class TestMyKMeans(unittest.TestCase):

    def test_sq_distances(self):
        """Sprawdzanie obliczania kwadratów odległości."""
        print("\n" + "=" * 65)
        print("Sprawdzanie obliczania kwadratów odległości (_sq_distances)")

        X = np.array([[0.0, 0.0], [3.0, 4.0]])
        C = np.array([[0.0, 0.0], [1.0, 1.0]])
        print(f"Dane - punkty X:\n{X}")
        print(f"Dane - centroidy C:\n{C}")

        model = MyKMeans()
        dist = model._sq_distances(X, C)
        expected = np.array([[0.0, 2.0], [25.0, 13.0]])

        print(f"Obliczono:\n{dist}")
        print(f"Oczekiwano:\n{expected}")

        np.testing.assert_allclose(dist, expected)

    def test_finds_clear_clusters(self):
        """Sprawdzanie wyznaczania 2 wyraźnych klastrów, centroidów i inercji."""
        print("\n" + "=" * 65)
        print("Sprawdzanie wyznaczania 2 wyraźnych klastrów, centroidów oraz inercji")

        X = np.array([
            [0, 0], [0, 2], [2, 0], [2, 2],
            [100, 100], [100, 102], [102, 100], [102, 102]
        ])
        print(f"Dane - punkty X (8 punktów w 2 grupach):\n{X.tolist()}")

        model = MyKMeans(n_clusters=2, random_state=42)
        model.fit(X)

        sorted_centers = model.cluster_centers_[np.argsort(model.cluster_centers_[:, 0])]
        expected_centers = np.array([[1.0, 1.0], [101.0, 101.0]])

        print(f"Przypisane etykiety (labels_): {model.labels_}")
        print(f"Znalezione centroidy (posortowane):\n{sorted_centers}")
        print(f"Oczekiwane centroidy:\n{expected_centers}")
        print(f"Liczba iteracji: {model.n_iter_} | Inercja: {model.inertia_} (oczekiwano: 16.0)")

        np.testing.assert_allclose(sorted_centers, expected_centers)
        self.assertEqual(len(set(model.labels_[:4])), 1)
        self.assertEqual(len(set(model.labels_[4:])), 1)
        self.assertNotEqual(model.labels_[0], model.labels_[4])
        self.assertAlmostEqual(model.inertia_, 16.0)

    def test_predict_and_fit_predict(self):
        """Sprawdzanie działania metod predict() i fit_predict()."""
        print("\n" + "=" * 65)
        print("Sprawdzanie działania metod fit_predict() oraz predict() dla nowych danych")

        X_train = np.array([[0, 0], [0, 1], [10, 10], [10, 11]])
        X_new = np.array([[0.1, 0.2], [9.8, 10.5]])
        print(f"Dane treningowe:\n{X_train.tolist()}")
        print(f"Nowe punkty do przewidzenia:\n{X_new.tolist()}")

        model = MyKMeans(n_clusters=2, random_state=42)
        labels_fit_predict = model.fit_predict(X_train)
        preds = model.predict(X_new)

        print(f"Etykiety treningowe (fit_predict): {labels_fit_predict}")
        print(f"Przewidziane klastry dla nowych danych (predict): {preds}")
        print(f"Oczekiwano: [{model.labels_[0]}, {model.labels_[2]}]")

        np.testing.assert_array_equal(labels_fit_predict, model.labels_)
        self.assertEqual(preds[0], model.labels_[0])
        self.assertEqual(preds[1], model.labels_[2])

    def test_random_state_reproducibility(self):
        """Sprawdzanie powtarzalności wyników dla tego samego random_state."""
        print("\n" + "=" * 65)
        print("Sprawdzanie powtarzalności wyników dla identycznego parametru random_state")

        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 3))
        print(f"Dane: losowa macierz o kształcie {X.shape}, n_clusters=4, random_state=123")
        print(f"Przykładowe 3 pierwsze punkty:\n{np.round(X[:3], 3)}")

        m1 = MyKMeans(n_clusters=4, random_state=123).fit(X)
        m2 = MyKMeans(n_clusters=4, random_state=123).fit(X)

        max_diff = np.max(np.abs(m1.cluster_centers_ - m2.cluster_centers_))
        print(f"Maksymalna różnica między centroidami z obu uruchomień: {max_diff}")
        print(f"Identyczność etykiet: {np.array_equal(m1.labels_, m2.labels_)}")

        np.testing.assert_allclose(m1.cluster_centers_, m2.cluster_centers_)
        np.testing.assert_array_equal(m1.labels_, m2.labels_)

    def test_edge_case_single_cluster(self):
        """Sprawdzanie przypadku brzegowego: n_clusters=1."""
        print("\n" + "=" * 65)
        print("Sprawdzanie przypadku brzegowego: pojedynczy klaster (centroid = średnia całości)")

        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        print(f"Dane X:\n{X.tolist()}")

        model = MyKMeans(n_clusters=1, random_state=1).fit(X)

        print(f"Znaleziony centroid: {model.cluster_centers_.tolist()} (oczekiwano: [[3.0, 4.0]])")
        print(f"Etykiety: {model.labels_}")

        np.testing.assert_allclose(model.cluster_centers_, [[3.0, 4.0]])
        np.testing.assert_array_equal(model.labels_, [0, 0, 0])

    def test_edge_case_clusters_equal_samples(self):
        """Sprawdzanie przypadku brzegowego: liczba klastrów równa liczbie próbek."""
        print("\n" + "=" * 65)
        print("Sprawdzanie przypadku brzegowego: n_clusters == liczba próbek (inercja = 0)")

        X = np.array([[1.0, 1.0], [5.0, 5.0], [9.0, 2.0]])
        print(f"Dane X (3 punkty, n_clusters=3):\n{X.tolist()}")

        model = MyKMeans(n_clusters=3, random_state=1).fit(X)

        print(f"Etykiety: {model.labels_}")
        print(f"Obliczona inercja: {model.inertia_} (oczekiwano: 0.0)")

        self.assertAlmostEqual(model.inertia_, 0.0)
        self.assertEqual(len(set(model.labels_)), 3)

    def test_validation_errors(self):
        """Sprawdzanie zgłaszania błędów dla niepoprawnych danych wejściowych."""
        print("\n" + "=" * 65)
        print("Sprawdzanie zgłaszania wyjątków ValueError dla niepoprawnych danych")

        X = np.array([[1, 2], [3, 4], [5, 6]])
        model = MyKMeans(n_clusters=2)

        print("1) Wywołanie predict(X) przed fit():")
        with self.assertRaises(ValueError) as cm:
            model.predict(X)
        print(f"   -> Zgłoszono oczekiwany błąd: {cm.exception}")

        X_1d = np.array([1, 2, 3])
        print(f"2) Przekazanie tablicy 1D {X_1d.tolist()} do fit():")
        with self.assertRaises(ValueError) as cm:
            model.fit(X_1d)
        print(f"   -> Zgłoszono oczekiwany błąd: {cm.exception}")

        print("3) Ustawienie n_clusters=0:")
        with self.assertRaises(ValueError) as cm:
            MyKMeans(n_clusters=0).fit(X)
        print(f"   -> Zgłoszono oczekiwany błąd: {cm.exception}")

        print(f"4) Ustawienie n_clusters=10 (więcej niż {len(X)} próbki):")
        with self.assertRaises(ValueError) as cm:
            MyKMeans(n_clusters=10).fit(X)
        print(f"   -> Zgłoszono oczekiwany błąd: {cm.exception}")


if __name__ == "__main__":
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
    unittest.main(testRunner=runner)