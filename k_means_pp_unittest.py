import sys
import unittest
import numpy as np
from MyKMeansPlusPlusClass import MyKMeans


class TestMyKMeansPlusPlus(unittest.TestCase):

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
        x_sq = np.sum(X ** 2, axis=1, keepdims=True)
        dist_cached = model._sq_distances(X, C, x_sq=x_sq)
        expected = np.array([[0.0, 2.0], [25.0, 13.0]])

        print(f"Obliczono:\n{dist}")
        print(f"Oczekiwano:\n{expected}")

        np.testing.assert_allclose(dist, expected)
        np.testing.assert_allclose(dist_cached, expected)

    def test_finds_clear_clusters(self):
        """Sprawdzanie wyznaczania 2 wyraźnych klastrów, centroidów i inercji."""
        print("\n" + "=" * 65)
        print("Sprawdzanie wyznaczania 2 wyraźnych klastrów, centroidów oraz inercji (k-means++)")

        X = np.array([
            [0, 0], [0, 2], [2, 0], [2, 2],
            [100, 100], [100, 102], [102, 100], [102, 102]
        ])
        print(f"Dane - punkty X (8 punktów w 2 grupach):\n{X.tolist()}")

        model = MyKMeans(n_clusters=2, init="k-means++", random_state=42)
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

        model = MyKMeans(n_clusters=2, init="k-means++", random_state=42)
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

        m1 = MyKMeans(n_clusters=4, init="k-means++", random_state=123).fit(X)
        m2 = MyKMeans(n_clusters=4, init="k-means++", random_state=123).fit(X)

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

        model = MyKMeans(n_clusters=1, init="k-means++", random_state=1).fit(X)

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

        model = MyKMeans(n_clusters=3, init="k-means++", random_state=1).fit(X)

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
        print(f" -> Zgłoszono oczekiwany błąd: {cm.exception}")

        X_1d = np.array([1, 2, 3])
        print(f"2) Przekazanie tablicy 1D {X_1d.tolist()} do fit():")
        with self.assertRaises(ValueError) as cm:
            model.fit(X_1d)
        print(f" -> Zgłoszono oczekiwany błąd: {cm.exception}")

        print("3) Ustawienie n_clusters=0:")
        with self.assertRaises(ValueError) as cm:
            MyKMeans(n_clusters=0).fit(X)
        print(f" -> Zgłoszono oczekiwany błąd: {cm.exception}")

        print(f"4) Ustawienie n_clusters=10 (więcej niż {len(X)} próbki):")
        with self.assertRaises(ValueError) as cm:
            MyKMeans(n_clusters=10).fit(X)
        print(f" -> Zgłoszono oczekiwany błąd: {cm.exception}")

        print("5) Ustawienie niepoprawnego parametru init='invalid':")
        with self.assertRaises(ValueError) as cm:
            MyKMeans(init="invalid")
        print(f" -> Zgłoszono oczekiwany błąd: {cm.exception}")

    # =========================================================================
    # TESTY BEZPOŚREDNIO SPRAWDZAJĄCE INICJALIZACJĘ K-MEANS++
    # =========================================================================

    def test_kmeans_pp_picks_one_centroid_per_well_separated_cluster(self):
        """Sprawdzanie, czy _init_centroids_kmeans_pp trafia po 1 punkcie w każdy oddalony klaster."""
        print("\n" + "=" * 65)
        print("Sprawdzanie inicjalizacji k-means++ na 3 silnie odseparowanych klastrach")

        rng_data = np.random.default_rng(7)
        c0 = rng_data.normal(loc=[0.0, 0.0], scale=0.01, size=(20, 2))
        c1 = rng_data.normal(loc=[1000.0, 0.0], scale=0.01, size=(20, 2))
        c2 = rng_data.normal(loc=[0.0, 1000.0], scale=0.01, size=(20, 2))
        X = np.vstack([c0, c1, c2])
        true_centers = np.array([[0.0, 0.0], [1000.0, 0.0], [0.0, 1000.0]])

        model = MyKMeans(n_clusters=3, init="k-means++")

        for seed in range(10):
            rng = np.random.default_rng(seed)
            centroids = model._init_centroids_kmeans_pp(X, rng)

            self.assertEqual(centroids.shape, (3, 2))

            # Każdy wybrany centroid musi pochodzić ze zbioru X
            dist_to_X = model._sq_distances(centroids, X)
            self.assertTrue(np.all(np.min(dist_to_X, axis=1) < 1e-12))

            # Każdy z 3 klastrów powinien otrzymać dokładnie jeden początkowy centroid
            dist_to_true = model._sq_distances(true_centers, centroids)
            nearest_cluster = np.argmin(dist_to_true, axis=0)
            self.assertEqual(set(nearest_cluster.tolist()), {0, 1, 2})
            self.assertTrue(np.all(np.min(dist_to_true, axis=1) < 1.0))

        print("We wszystkich 10 losowaniach k-means++ wybrał dokładnie po 1 centroidzie z każdego klastra.")

    def test_kmeans_pp_probability_proportional_to_sq_distance(self):
        """Sprawdzanie, czy prawdopodobieństwo wyboru w k-means++ jest proporcjonalne do D(x)^2."""
        print("\n" + "=" * 65)
        print("Sprawdzanie rozkładu prawdopodobieństwa P(x) ~ D(x)^2 w _init_centroids_kmeans_pp")

        # Dla pierwszego centroidu w [0, 0]:
        # D([1, 0])^2 = 1, D([3, 0])^2 = 9 -> teoretyczne P([3, 0]) = 9 / (1 + 9) = 0.90
        X = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
        model = MyKMeans(n_clusters=2, init="k-means++")
        rng = np.random.default_rng(42)

        second_choices_x = []
        for _ in range(3000):
            centroids = model._init_centroids_kmeans_pp(X, rng)
            if np.allclose(centroids[0], [0.0, 0.0]):
                second_choices_x.append(centroids[1, 0])

        freq_at_3 = float(np.mean(np.isclose(second_choices_x, 3.0)))
        print(f"Liczba prób z pierwszym centroidem [0, 0]: {len(second_choices_x)}")
        print(f"Częstość wyboru [3, 0] jako 2. centroidu: {freq_at_3:.4f} (oczekiwano: 0.9000)")

        self.assertGreater(len(second_choices_x), 500)
        self.assertAlmostEqual(freq_at_3, 0.9, delta=0.05)

    def test_kmeans_pp_zero_total_distance_with_duplicates(self):
        """Sprawdzanie gałęzi awaryjnej total == 0.0 przy duplikatach w X."""
        print("\n" + "=" * 65)
        print("Sprawdzanie obsługi duplikatów (gałąź total == 0.0) w k-means++")

        # 1) Wszystkie punkty identyczne
        X_same = np.full((6, 2), 5.0)
        model_same = MyKMeans(n_clusters=3, init="k-means++", random_state=42).fit(X_same)
        print(f"Identyczne punkty -> inertia_: {model_same.inertia_}, NaN: {np.isnan(model_same.cluster_centers_).any()}")
        self.assertFalse(np.isnan(model_same.cluster_centers_).any())
        self.assertAlmostEqual(model_same.inertia_, 0.0)

        # 2) Tylko 2 unikalne punkty przy n_clusters=4
        X_dups = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 10.0], [10.0, 10.0], [0.0, 0.0]])
        model_dups = MyKMeans(n_clusters=4, init="k-means++", random_state=42)
        rng = np.random.default_rng(42)
        centroids = model_dups._init_centroids_kmeans_pp(X_dups, rng)
        model_dups.fit(X_dups)

        print(f"Duplikaty (k=4, 2 unikalne) -> inertia_: {model_dups.inertia_}, NaN: {np.isnan(centroids).any()}")
        self.assertEqual(centroids.shape, (4, 2))
        self.assertFalse(np.isnan(centroids).any())
        self.assertAlmostEqual(model_dups.inertia_, 0.0)

    def test_kmeans_pp_outperforms_random_on_imbalanced_clusters(self):
        """Sprawdzanie przewagi k-means++ nad random na klastrach o silnie nierównej liczności."""
        print("\n" + "=" * 65)
        print("Sprawdzanie jakości k-means++ vs random przy niezbalansowanych klastrach (200 vs 5 vs 5)")

        rng_data = np.random.default_rng(99)
        big_cluster = rng_data.normal(loc=[0.0, 0.0], scale=0.1, size=(200, 2))
        small_1 = rng_data.normal(loc=[50.0, 0.0], scale=0.1, size=(5, 2))
        small_2 = rng_data.normal(loc=[0.0, 50.0], scale=0.1, size=(5, 2))
        X = np.vstack([big_cluster, small_1, small_2])

        inertias_kpp = [
            MyKMeans(n_clusters=3, init="k-means++", max_iter=1, random_state=s).fit(X).inertia_
            for s in range(10)
        ]
        inertias_rand = [
            MyKMeans(n_clusters=3, init="random", max_iter=1, random_state=s).fit(X).inertia_
            for s in range(10)
        ]

        mean_kpp = float(np.mean(inertias_kpp))
        mean_rand = float(np.mean(inertias_rand))
        print(f"Średnia inercja po 1 iteracji -> k-means++: {mean_kpp:.2f} | random: {mean_rand:.2f}")

        self.assertLess(mean_kpp, 20.0)
        self.assertGreater(mean_rand, 1000.0)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
    unittest.main(testRunner=runner)
