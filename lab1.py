import numpy as np


def generate_horizontal_plane(width: float, length: float, num_points: int = 5000, z: float = 0.0) -> np.ndarray:

    x = np.random.uniform(0, width, num_points)
    y = np.random.uniform(0, length, num_points)
    z_coords = np.full(num_points, z)
    return np.column_stack((x, y, z_coords))


def generate_vertical_plane(width: float, height: float, num_points: int = 5000, y: float = 0.0) -> np.ndarray:

    x = np.random.uniform(0, width, num_points)
    y_coords = np.full(num_points, y)
    z = np.random.uniform(0, height, num_points)
    return np.column_stack((x, y_coords, z))


def generate_cylinder(radius: float, height: float, num_points: int = 10000) -> np.ndarray:

    theta = np.random.uniform(0, 2 * np.pi, num_points)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    z = np.random.uniform(0, height, num_points)
    return np.column_stack((x, y, z))


def save_to_xyz(filename: str, points: np.ndarray) -> None:

    np.savetxt(filename, points, fmt="%.6f", delimiter=" ")


if __name__ == "__main__":
    cloud_horizontal = generate_horizontal_plane(width=10.0, length=5.0)
    save_to_xyz("pozioma.xyz", cloud_horizontal)

    cloud_vertical = generate_vertical_plane(width=10.0, height=4.0)
    save_to_xyz("pionowa.xyz", cloud_vertical)

    cloud_cylinder = generate_cylinder(radius=3.0, height=8.0)
    save_to_xyz("cylinder.xyz", cloud_cylinder)

    print("Wygenerowano i zapisano pliki .xyz.")