
import math
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ICON_DIR = ROOT / "public" / "icons"
ICON_DIR.mkdir(parents=True, exist_ok=True)

GREEN = (22, 101, 52, 255)
LIGHT_GREEN = (134, 239, 172, 255)
WHITE = (255, 255, 255, 255)


def inside_polygon(x, y, points):
    inside = False
    j = len(points) - 1
    for i in range(len(points)):
        xi, yi = points[i]
        xj, yj = points[j]
        if (yi > y) != (yj > y):
            cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < cross:
                inside = not inside
        j = i
    return inside


def make_png(size, output):
    pixels = bytearray()

    # Leaf shape, scaled to the icon dimensions.
    leaf = [
        (0.50, 0.19),
        (0.69, 0.28),
        (0.78, 0.46),
        (0.69, 0.66),
        (0.50, 0.79),
        (0.31, 0.66),
        (0.22, 0.46),
        (0.31, 0.28),
    ]

    points = [(x * size, y * size) for x, y in leaf]

    for y in range(size):
        pixels.append(0)  # PNG filter type: None
        for x in range(size):
            nx = (x + 0.5) / size
            ny = (y + 0.5) / size

            if inside_polygon(x + 0.5, y + 0.5, points):
                color = LIGHT_GREEN
            else:
                color = GREEN

            # Draw a simple white leaf vein.
            vein_x = 0.50 + (ny - 0.49) * 0.18
            if 0.31 <= ny <= 0.68 and abs(nx - vein_x) < 0.008:
                color = WHITE

            pixels.extend(color)

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    png = bytearray(b"\x89PNG\r\n\x1a\n")
    png.extend(chunk(
        b"IHDR",
        struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    ))
    png.extend(chunk(b"IDAT", zlib.compress(bytes(pixels), 9)))
    png.extend(chunk(b"IEND", b""))

    output.write_bytes(png)


for size in (192, 512):
    path = ICON_DIR / f"icon-{size}.png"
    make_png(size, path)
    print(f"Created: {path}")

print("FarmSaathi PWA icons created successfully.")
