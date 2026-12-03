import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import fetch_openml
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from MyKMeansPlusPlusClass import MyKMeans


# Wczytanie pełnego zbioru MNIST
print("Wczytywanie zbioru MNIST...")
mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")

# Normalizacja pikseli z [0, 255] do [0, 1]
X = mnist.data / 255.0
y_true = mnist.target.astype(int)
n_clusters = 10

RANDOM_STATE = 50

print(f"Dane MNIST: {X.shape[0]} obrazków, {X.shape[1]} cech (28x28 pikseli), {n_clusters} klastrów\n")

# Szybka rozgrzewka na 200 obrazkach (uruchamia wątki OpenMP/Cythona przed pomiarem)
MyKMeans(n_clusters=n_clusters, max_iter=2, random_state=RANDOM_STATE).fit(X[:200])
KMeans(n_clusters=n_clusters, max_iter=2, random_state=RANDOM_STATE).fit(X[:200])

# Trenowanie i pomiar obu modeli na całym zbiorze
print("Liczenie MyKMeans...")
t0 = time.perf_counter()
my_model = MyKMeans(n_clusters=n_clusters, max_iter=300, tol=1e-4, random_state=RANDOM_STATE).fit(X)
my_time = time.perf_counter() - t0

print("Liczenie sklearn KMeans...")
t0 = time.perf_counter()
sk_model = KMeans(n_clusters=n_clusters, max_iter=300, tol=1e-4, random_state=RANDOM_STATE).fit(X)
sk_time = time.perf_counter() - t0

# Porównanie metryk w terminalu
ari_models = adjusted_rand_score(my_model.labels_, sk_model.labels_)
ari_my_true = adjusted_rand_score(y_true, my_model.labels_)
ari_sk_true = adjusted_rand_score(y_true, sk_model.labels_)

# Dopasowanie 1-do-1 centroidów MyKMeans do centroidów sklearn (żeby porównać te same cyfry)
dist_centers = np.sum(
    (my_model.cluster_centers_[:, None, :] - sk_model.cluster_centers_[None, :, :]) ** 2,
    axis=2
)
row_ind, col_ind = linear_sum_assignment(dist_centers)
max_center_diff = np.max(
    np.abs(my_model.cluster_centers_[row_ind] - sk_model.cluster_centers_[col_ind])
)

header_label = f"METRYKA (MNIST {X.shape[0]}, 784D)"
print("=" * 64)
print(f"{header_label:<30} | {'MyKMeans':<13} | {'sklearn KMeans':<14}")
print("-" * 64)
print(f"{'Inercja (WCSS)':<30} | {my_model.inertia_:<13.2f} | {sk_model.inertia_:<14.2f}")
print(f"{'Liczba iteracji':<30} | {my_model.n_iter_:<13d} | {sk_model.n_iter_:<14d}")
print(f"{'Czas wykonania (ms)':<30} | {my_time*1000:<13.2f} | {sk_time*1000:<14.2f}")
print(f"{'ARI vs prawdziwe cyfry':<30} | {ari_my_true:<13.4f} | {ari_sk_true:<14.4f}")
print("=" * 64)
print(f"Zgodność MyKMeans vs sklearn (ARI, max 1.0): {ari_models:.4f}")
print(f"Maks. różnica współrzędnych dopasowanych centroidów: {max_center_diff:.6f}")

# Wykres 2x10: uśrednione cyfry (centroidy) znalezione przez oba modele
fig, axes = plt.subplots(2, n_clusters, figsize=(16, 4.5))

for i in range(n_clusters):
    my_img = my_model.cluster_centers_[row_ind[i]].reshape(28, 28)
    sk_img = sk_model.cluster_centers_[col_ind[i]].reshape(28, 28)

    axes[0, i].imshow(my_img, cmap="gray")
    axes[0, i].set_title(f"Klaster {i}", fontsize=10)
    axes[0, i].set_xticks([])
    axes[0, i].set_yticks([])

    axes[1, i].imshow(sk_img, cmap="gray")
    axes[1, i].set_xticks([])
    axes[1, i].set_yticks([])

axes[0, 0].set_ylabel(
    f"MyKMeans\n({my_time*1000:.0f} ms, {my_model.n_iter_} it.)",
    fontsize=10, fontweight="bold"
)
axes[1, 0].set_ylabel(
    f"sklearn\n({sk_time*1000:.0f} ms, {sk_model.n_iter_} it.)",
    fontsize=10, fontweight="bold"
)

plt.suptitle(
    f"Centroidy MNIST (28x28) — MyKMeans (inercja: {my_model.inertia_:.1f}) vs "
    f"sklearn (inercja: {sk_model.inertia_:.1f}) | ARI = {ari_models:.2f}",
    fontsize=12,
    fontweight="bold"
)
plt.tight_layout()
plt.show()