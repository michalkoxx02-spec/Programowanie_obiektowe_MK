import csv
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
import pyransac3d as pyrsc


def generate_xyz(filename="chmury_lab2.xyz"):
    n = 5000
    pozioma = np.column_stack((np.random.uniform(0, 10, n), np.random.uniform(0, 5, n), np.zeros(n)))
    pionowa = np.column_stack((np.random.uniform(25, 35, n), np.zeros(n), np.random.uniform(0, 4, n)))
    t = np.random.uniform(0, 2 * np.pi, n)
    cylinder = np.column_stack((3 * np.cos(t), 25 + 3 * np.sin(t), np.random.uniform(0, 8, n)))
    np.savetxt(filename, np.vstack((pozioma, pionowa, cylinder)), fmt="%.4f")


def load_xyz(filename):
    with open(filename) as f:
        for row in csv.reader(f, delimiter=" "):
            yield float(row[0]), float(row[1]), float(row[2])


def ransac_plane(points, thresh=0.05, iters=300):
    best_n, best_d, best_count = None, None, 0

    for _ in range(iters):
        p1, p2, p3 = points[np.random.choice(len(points), 3, replace=False)]
        n = np.cross(p2 - p1, p3 - p1)
        norm = np.linalg.norm(n)
        if norm == 0:
            continue

        n = n / norm
        d = -np.dot(n, p1)
        count = np.sum(np.abs(points @ n + d) < thresh)

        if count > best_count:
            best_n, best_d, best_count = n, d, count

    return best_n, best_d


def check_plane(points, n, d):
    norm = np.linalg.norm(n)
    n, d = n / norm, d / norm
    mean_dist = np.mean(np.abs(points @ n + d))

    if mean_dist > 0.05:
        status = "nie jest płaszczyzną"
    elif abs(n[2]) > 0.9:
        status = "płaszczyzna pozioma"
    else:
        status = "płaszczyzna pionowa"

    print(f"Normalny: {np.round(n, 3)} -> {status}")


generate_xyz()
cloud = np.array(list(load_xyz("chmury_lab2.xyz")))

print("K-Means + własny RANSAC:")
labels_km = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(cloud)
for k in range(3):
    pts = cloud[labels_km == k]
    n, d = ransac_plane(pts)
    check_plane(pts, n, d)

print("\nDBSCAN + pyransac3d:")
labels_db = DBSCAN(eps=1.0, min_samples=10).fit_predict(cloud)
for k in set(labels_db) - {-1}:
    pts = cloud[labels_db == k]
    eq, _ = pyrsc.Plane().fit(pts, thresh=0.05, maxIteration=300)
    check_plane(pts, np.array(eq[:3]), eq[3])