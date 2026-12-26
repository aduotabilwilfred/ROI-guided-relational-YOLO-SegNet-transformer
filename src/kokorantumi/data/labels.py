"""Read polygon labels and place them, and the X-ray, on a square canvas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# A coordinate above this must be in pixels; between 1.0 and this it is
# treated as annotation overflow and clipped.
PIXEL_COORD_THRESHOLD = 1.5


@dataclass
class Annotation:
    """One parsed annotation, in normalised [0, 1] coordinates."""

    class_id: int
    points: list[tuple[float, float]]
    kind: str  # 'polygon' | 'obb' | 'box'


@dataclass
class ParseResult:
    annotations: list[Annotation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    was_empty: bool = False  # genuine background: file present, no lines
    converted_from_pixels: bool = False

    @property
    def ok(self) -> bool:
        return not self.errors


def _normalise_coords(
    coords: Sequence[float], height: int, width: int
) -> tuple[list[float], bool]:
    """Convert a flat coord list to normalised [0, 1], detecting pixel input."""
    from_pixels = max(coords) > PIXEL_COORD_THRESHOLD
    if from_pixels:
        coords = [c / width if i % 2 == 0 else c / height for i, c in enumerate(coords)]
    return [min(1.0, max(0.0, c)) for c in coords], from_pixels


def parse_label_file(
    path: Path, height: int, width: int, class_map: dict[str, int] | None = None
) -> ParseResult:
    """Parse one YOLO-style TXT label file.

    Accepts, per line:
      * `class cx cy w h`                    - axis-aligned detection box
      * `class x1 y1 x2 y2 x3 y3 ...`        - polygon or oriented box
    where `class` is an integer id or a name present in data.yaml.

    Unlike the original, a line that cannot be parsed produces an entry in
    `errors` rather than being skipped silently.
    """
    result = ParseResult()

    try:
        raw_lines = path.read_text().splitlines()
    except OSError as exc:
        result.errors.append(f"unreadable: {exc}")
        return result

    lines = [ln.strip() for ln in raw_lines if ln.strip()]
    if not lines:
        result.was_empty = True
        return result

    for line_no, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) < 5:
            result.errors.append(
                f"line {line_no}: only {len(parts)} fields, need at least 5"
            )
            continue

        # -- class token: integer id, or a name resolved via data.yaml --
        token = parts[0]
        try:
            class_id = int(token)
        except ValueError:
            if class_map and token in class_map:
                class_id = class_map[token]
            else:
                known = sorted(class_map) if class_map else []
                result.errors.append(
                    f"line {line_no}: class '{token}' is not an integer and "
                    f"is not in data.yaml names {known}"
                )
                continue

        try:
            coords = [float(v) for v in parts[1:]]
        except ValueError as exc:
            result.errors.append(f"line {line_no}: non-numeric coordinate ({exc})")
            continue

        if len(coords) == 4:
            # Axis-aligned YOLO detection box -> expand to 4 corners so the
            # rest of the pipeline has a single representation.
            coords, from_pixels = _normalise_coords(coords, height, width)
            cx, cy, bw, bh = coords
            x0, x1 = cx - bw / 2, cx + bw / 2
            y0, y1 = cy - bh / 2, cy + bh / 2
            points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            result.annotations.append(Annotation(class_id, points, "box"))
            result.converted_from_pixels |= from_pixels
            continue

        if len(coords) % 2 != 0:
            result.errors.append(
                f"line {line_no}: {len(coords)} coordinates is odd; "
                "polygon coordinates must come in x,y pairs"
            )
            continue

        if len(coords) < 6:
            result.errors.append(
                f"line {line_no}: {len(coords) // 2} points is too few for a "
                "polygon (need 3+)"
            )
            continue

        coords, from_pixels = _normalise_coords(coords, height, width)
        points = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
        kind = "obb" if len(points) == 4 else "polygon"
        result.annotations.append(Annotation(class_id, points, kind))
        result.converted_from_pixels |= from_pixels

    return result


@dataclass
class Letterbox:
    """Scale-and-pad transform mapping an original image into a square canvas."""

    original_h: int
    original_w: int
    target: int
    scale: float
    new_h: int
    new_w: int
    pad_top: int
    pad_left: int

    @classmethod
    def build(cls, height: int, width: int, target: int) -> Letterbox:
        if target <= 0:  # resizing disabled: identity transform
            return cls(height, width, 0, 1.0, height, width, 0, 0)
        scale = target / max(height, width)
        new_h, new_w = round(height * scale), round(width * scale)
        new_h, new_w = min(new_h, target), min(new_w, target)
        return cls(
            height,
            width,
            target,
            scale,
            new_h,
            new_w,
            (target - new_h) // 2,
            (target - new_w) // 2,
        )

    @property
    def output_size(self) -> tuple[int, int]:
        if self.target <= 0:
            return self.original_h, self.original_w
        return self.target, self.target

    def apply_image(self, image: np.ndarray, pad_value: int = 0) -> np.ndarray:
        if self.target <= 0:
            return image
        # INTER_AREA is the correct anti-aliased choice for downscaling;
        # Lanczos aliases and rings when shrinking.
        interp = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LANCZOS4
        resized = cv2.resize(image, (self.new_w, self.new_h), interpolation=interp)
        return cv2.copyMakeBorder(
            resized,
            self.pad_top,
            self.target - self.new_h - self.pad_top,
            self.pad_left,
            self.target - self.new_w - self.pad_left,
            cv2.BORDER_CONSTANT,
            value=pad_value,
        )

    def apply_points(
        self, points: Sequence[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        """Map normalised points in the original frame to pixels in the output.

        Doing the transform on coordinates means the mask is filled once, at
        the final resolution, and never resampled.
        """
        out = []
        for nx, ny in points:
            px = nx * self.original_w
            py = ny * self.original_h
            if self.target > 0:
                px = px * self.scale + self.pad_left
                py = py * self.scale + self.pad_top
            out.append((px, py))
        return out
