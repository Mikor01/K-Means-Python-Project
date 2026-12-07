import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

#from MyKMeansPlusPlusClass import MyKMeans
from MyKMeansClass import MyKMeans

def benchmark_fit(model_factory, X, warmup=2, runs=20):
    for _ in range(warmup):
        model_factory().fit(X)

    times = []
    for _ in range(runs):
        model = model_factory()
        t0 = time.perf_counter()
        model.fit(X)
        times.append(time.perf_counter() - t0)

    return float(np.median(times)), model


# Wczytanie danych Iris (150 próbek, 4 cechy, 3 klastry)
iris = load_iris()
X = iris.data
n_clusters = 3

WARMUP = 2
RUNS = 20

# Trenowanie i pomiar obu modeli na wszystkich 4 cechach
my_time, my_model = benchmark_fit(
    lambda: MyKMeans(n_clusters=n_clusters, max_iter=300, tol=1e-4, random_state=70),
    X,
    warmup=WARMUP,
    runs=RUNS
)

sk_time, sk_model = benchmark_fit(
    lambda: KMeans(n_clusters=n_clusters, max_iter=300, tol=1e-4, random_state=70),
    X,
    warmup=WARMUP,
    runs=RUNS
)

# Porównanie metryk w terminalu
ari = adjusted_rand_score(my_model.labels_, sk_model.labels_)

my_centers_sorted = my_model.cluster_centers_[np.lexsort(my_model.cluster_centers_.T[::-1])]
sk_centers_sorted = sk_model.cluster_centers_[np.lexsort(sk_model.cluster_centers_.T[::-1])]
max_center_diff = np.max(np.abs(my_centers_sorted - sk_centers_sorted))

print("=" * 60)
print(f"{'METRYKA (Iris, 4D)':<28} | {'MyKMeans':<12} | {'sklearn KMeans':<14}")
print("-" * 60)
print(f"{'Inercja (WCSS)':<28} | {my_model.inertia_:<12.4f} | {sk_model.inertia_:<14.4f}")
print(f"{'Liczba iteracji':<28} | {my_model.n_iter_:<12d} | {sk_model.n_iter_:<14d}")
print(f"{'Mediana czasu (ms)':<28} | {my_time*1000:<12.3f} | {sk_time*1000:<14.3f}")
print("=" * 60)
print(f"Zgodność przypisań (ARI, max 1.0): {ari:.4f}")
print(f"Maks. różnica współrzędnych centroidów: {max_center_diff:.6f}")

# Dopasowanie kolorów klastrów między modelami
dist_centers = np.sum((sk_model.cluster_centers_[:, None, :] - my_model.cluster_centers_[None, :, :]) ** 2, axis=2)
mapping = np.argmin(dist_centers, axis=1)
sk_labels_plot = mapping[sk_model.labels_] if len(set(mapping)) == n_clusters else sk_model.labels_

# Rysowanie siatki 2x2 wykresów
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex="row", sharey="row")

views = [
    (0, 1, "Działki kielicha (cechy 0 i 1)"),
    (2, 3, "Płatki (cechy 2 i 3)"),
]

models_info = [
    ("MyKMeans (własna implementacja)", my_model, my_model.labels_, my_time),
    ("scikit-learn KMeans", sk_model, sk_labels_plot, sk_time),
]

for row, (fx, fy, view_name) in enumerate(views):
    for col, (model_name, model, labels, elapsed) in enumerate(models_info):
        ax = axes[row, col]
        ax.scatter(
            X[:, fx], X[:, fy],
            c=labels, cmap="viridis", s=45, edgecolors="black", linewidth=0.4
        )
        ax.scatter(
            model.cluster_centers_[:, fx], model.cluster_centers_[:, fy],
            c="red", marker="X", s=200, edgecolors="black", linewidth=1.2, label="Centroidy"
        )
        ax.set_title(
            f"{model_name} — {view_name}\n"
            f"Inercja: {model.inertia_:.2f} | Iteracje: {model.n_iter_} | Czas: {elapsed*1000:.2f} ms"
        )
        ax.set_xlabel(iris.feature_names[fx])
        if col == 0:
            ax.set_ylabel(iris.feature_names[fy])
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)

plt.suptitle(
    f"Porównanie MyKMeans vs scikit-learn na zbiorze Iris (Zgodność ARI = {ari:.2f})",
    fontsize=14,
    fontweight="bold"
)
plt.tight_layout()
plt.show()