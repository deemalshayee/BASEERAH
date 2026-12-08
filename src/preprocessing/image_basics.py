"""Lesson 1: digital image basics with OpenCV, NumPy, and Matplotlib.

Run from the repository root:
    python src/preprocessing/image_basics.py

Or give the path to an image:
    python src/preprocessing/image_basics.py path/to/photo.jpg

An image is a grid of pixels. A color image is commonly represented as a
NumPy array with shape (height, width, channels). OpenCV reads color channels
in BGR order; Matplotlib expects RGB order.
"""

from pathlib import Path
import argparse

import cv2
import matplotlib.pyplot as plt


def find_image(user_path: str | None) -> Path | None:
    """Use a supplied path, or look for the project's usual bus.jpg locations."""
    if user_path:
        return Path(user_path).expanduser()

    repository_root = Path(__file__).resolve().parents[2]
    candidates = (
        repository_root / "data" / "images" / "bus.jpg",
        repository_root / "bus.jpg",
    )
    return next((path for path in candidates if path.is_file()), None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore pixels in an image.")
    parser.add_argument(
        "image",
        nargs="?",
        help="image path (defaults to data/images/bus.jpg, then bus.jpg)",
    )
    args = parser.parse_args()

    image_path = find_image(args.image)
    if image_path is None:
        print("No bus.jpg found in data/images/ or the repository root.")
        print("Place bus.jpg in data/images/ or pass an image path as an argument.")
        return

    # imread decodes the file into an array. Its default color mode is BGR.
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        print(f"OpenCV could not read this image: {image_path}")
        print("Check that the path exists and that the file is a supported image.")
        return

    # NumPy/OpenCV images use (rows, columns, channels) = (height, width, 3).
    height, width, channels = image_bgr.shape
    print(f"Image: {image_path}")
    print(f"Height: {height} pixels")
    print(f"Width: {width} pixels")
    print(f"Channels: {channels} (B, G, R in OpenCV)")
    print(f"Array shape: {image_bgr.shape} (height, width, channels)")
    print(f"Data type: {image_bgr.dtype}")
    print("For uint8 images, each channel value is an integer from 0 to 255.")

    # A pixel is one location in the grid; a color pixel has three values.
    sample_y, sample_x = 0, 0
    print(
        f"Pixel at (x={sample_x}, y={sample_y}) in BGR: "
        f"{image_bgr[sample_y, sample_x]}"
    )
    center_y, center_x = height // 2, width // 2
    print(
        f"Center pixel at (x={center_x}, y={center_y}) in BGR: "
        f"{image_bgr[center_y, center_x]}"
    )

    # Matplotlib interprets the three channels as red, green, blue.
    # Reorder OpenCV's BGR array before showing it to get the right colors.
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    print(
        f"The same top-left pixel in RGB: {image_rgb[sample_y, sample_x]}"
    )

    plt.imshow(image_rgb)
    plt.title("Image shown as RGB (converted from OpenCV BGR)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
