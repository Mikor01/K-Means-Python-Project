import numpy as np


class MyKMeans:
    def __init__(self, n_clusters=3, init="k-means++", max_iter=300, tol=1e-4, random_state=None):
        if init not in ("k-means++", "random"):
            raise ValueError("init must be 'k-means++' or 'random'")
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _sq_distances(self, X, C, x_sq=None):
        if x_sq is None:
            x_sq = np.sum(X ** 2, axis=1, keepdims=True)
        c_sq = np.sum(C ** 2, axis=1)[None, :]
        return np.maximum(x_sq + c_sq - 2.0 * (X @ C.T), 0.0)

    def _init_centroids_kmeans_pp(self, X, rng):
        n, d = X.shape
        centroids = np.empty((self.n_clusters, d), dtype=float)

        first_idx = rng.integers(0, n)
        centroids[0] = X[first_idx]

        min_sq_dist = np.sum((X - centroids[0]) ** 2, axis=1)

        for k in range(1, self.n_clusters):
            total = np.sum(min_sq_dist)
            if total == 0.0:
                next_idx = rng.integers(0, n)
            else:
                probs = min_sq_dist / total
                next_idx = rng.choice(n, p=probs)

            centroids[k] = X[next_idx]

            if k < self.n_clusters - 1:
                dist_to_new = np.sum((X - centroids[k]) ** 2, axis=1)
                min_sq_dist = np.minimum(min_sq_dist, dist_to_new)

        return centroids

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X has to be a 2D table (n_samples, n_attributes)")

        n, d = X.shape

        if self.n_clusters < 1 or self.n_clusters > n:
            raise ValueError("n_clusters value must be between 1 and n_samples")

        rng = np.random.default_rng(self.random_state)

        if self.init == "k-means++":
            centroids = self._init_centroids_kmeans_pp(X, rng)
        else:
            idx = rng.choice(n, size=self.n_clusters, replace=False)
            centroids = X[idx].copy()

        x_sq = np.sum(X ** 2, axis=1, keepdims=True)

        for it in range(1, self.max_iter + 1):
            dist = self._sq_distances(X, centroids, x_sq=x_sq)
            labels = np.argmin(dist, axis=1)

            new_centroids = centroids.copy()
            for j in range(self.n_clusters):
                points_j = X[labels == j]
                if len(points_j) > 0:
                    new_centroids[j] = points_j.mean(axis=0)

            shift = np.sum((new_centroids - centroids) ** 2)
            centroids = new_centroids

            if shift <= self.tol:
                break

        dist = self._sq_distances(X, centroids, x_sq=x_sq)
        labels = np.argmin(dist, axis=1)

        self.cluster_centers_ = centroids
        self.labels_ = labels
        self.n_iter_ = it
        self.inertia_ = np.sum(dist[np.arange(n), labels])

        return self

    def predict(self, X):
        if not hasattr(self, "cluster_centers_"):
            raise ValueError("Call fit() before predict()")

        X = np.asarray(X, dtype=float)
        dist = self._sq_distances(X, self.cluster_centers_)
        return np.argmin(dist, axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_