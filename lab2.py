import csv
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
import pyransac3d as pyrsc


def generuj_plik(filename):
    n = 5000
    punkty = []

    x1 = np.random.uniform(0, 10, n)
    y1 = np.random.uniform(0, 5, n)
    z1 = np.zeros(n)
    punkty.extend(zip(x1, y1, z1))

    x2 = np.random.uniform(25, 35, n)
    y2 = np.zeros(n)
    z2 = np.random.uniform(0, 4, n)
    punkty.extend(zip(x2, y2, z2))

    kat = np.random.uniform(0, 2 * np.pi, n)
    x3 = 3 * np.cos(kat)
    y3 = 25 + 3 * np.sin(kat)
    z3 = np.random.uniform(0, 8, n)
    punkty.extend(zip(x3, y3, z3))

    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=' ')
        for p in punkty:
            writer.writerow(p)


def xyz_reader(filename):
    with open(filename, newline='') as csvfile:
        reader = csv.reader(csvfile, delimiter=' ')
        for x, y, z in reader:
            yield (float(x), float(y), float(z))


def ransac_plane(points, thresh=0.05, max_iter=300):
    best_W = np.zeros(3)
    best_D = 0.0
    best_model_size = 0

    for _ in range(max_iter):
        idx = np.random.choice(len(points), 3, replace=False)
        A = points[idx[0]]
        B = points[idx[1]]
        C = points[idx[2]]

        vec_vA = A - C
        vec_vB = B - C

        norm_vA = np.linalg.norm(vec_vA)
        norm_vB = np.linalg.norm(vec_vB)
        if norm_vA == 0 or norm_vB == 0:
            continue

        vec_uA = vec_vA / norm_vA
        vec_uB = vec_vB / norm_vB

        W = np.cross(vec_uA, vec_uB)
        norm_W = np.linalg.norm(W)
        if norm_W == 0:
            continue

        D = -np.sum(np.multiply(W, C))

        wx, wy, wz = W[0], W[1], W[2]
        distance_all_points = (wx * points[:, 0] + wy * points[:, 1] + wz * points[:, 2] + D) / norm_W

        inliers = np.where(np.abs(distance_all_points) <= thresh)[0]
        current_model_size = len(inliers)

        if current_model_size > best_model_size:
            best_model_size = current_model_size
            best_W = W / norm_W
            best_D = D / norm_W

    return best_W, best_D


def sprawdz_chmure(points, W, D):
    norm_W = np.linalg.norm(W)
    W = W / norm_W
    D = D / norm_W

    wx, wy, wz = W[0], W[1], W[2]
    distances = np.abs(wx * points[:, 0] + wy * points[:, 1] + wz * points[:, 2] + D)
    srednia = np.mean(distances)

    if srednia > 0.05:
        wynik = "nie jest płaszczyzną"
    elif abs(wz) > 0.9:
        wynik = "płaszczyzna pozioma"
    else:
        wynik = "płaszczyzna pionowa"

    print(f"Wektor normalny: [{wx:.3f}, {wy:.3f}, {wz:.3f}] -> {wynik}")


generuj_plik('chmury_lab2.xyz')

X = np.array(list(xyz_reader('chmury_lab2.xyz')))

clusterer = KMeans(n_clusters=3, n_init=10)
y_pred = clusterer.fit_predict(X)

klaster_0 = X[y_pred == 0]
klaster_1 = X[y_pred == 1]
klaster_2 = X[y_pred == 2]

print("K-Means + własny RANSAC:")
for chmura in [klaster_0, klaster_1, klaster_2]:
    wektor, wyraz_d = ransac_plane(chmura)
    sprawdz_chmure(chmura, wektor, wyraz_d)

dbscan = DBSCAN(eps=1.0, min_samples=10)
y_pred_db = dbscan.fit_predict(X)

print("\nDBSCAN + pyransac3d:")
for etykieta in np.unique(y_pred_db):
    if etykieta == -1:
        continue
    chmura = X[y_pred_db == etykieta]
    plane = pyrsc.Plane()
    best_eq, best_inliers = plane.fit(chmura, thresh=0.05, maxIteration=300)
    wektor = np.array(best_eq[:3])
    wyraz_d = best_eq[3]
    sprawdz_chmure(chmura, wektor, wyraz_d)