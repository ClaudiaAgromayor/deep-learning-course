"""NumPy essentials: creating, indexing, reshaping and reducing arrays."""
import numpy as np


def main() -> None:
    a = np.array([[1, 2, 4, 5, 7], [2, 6, 7, 1, 9]])
    print("shape:", a.shape, "| row 1:", a[1], "| a[1, 1]:", a[1, 1])
    print("slice a[0, 0:3]:", a[0, 0:3])
    print("reshape(5, 2):\n", a.reshape(5, 2))
    print("sum per column:", a.sum(axis=0), "| sum per row:", a.sum(axis=1))
    print("boolean mask a[a > 5]:", a[a > 5])

    # bool -> int -> float promotion
    flags = np.array([True, False])
    print((flags + 1).dtype, (flags + 1.5).dtype)

    # An RGB image is an (H, W, 3) array
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(4, 6, 3), dtype=np.uint8)
    red, green, blue = np.split(img, 3, axis=2)
    print("channel:", red.shape)
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    print("channels last:", np.stack([r, g, b], axis=2).shape)
    print("channels first:", np.stack([r, g, b], axis=0).shape)
    print("upside down:", np.flip(img, axis=0).shape)
    print("swap height and width:", np.transpose(img, (1, 0, 2)).shape)
    print("replace 255 with 50:", np.where(img == 255, 50, img).max())


if __name__ == "__main__":
    main()
