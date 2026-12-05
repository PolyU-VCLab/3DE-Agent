"""Deterministic full-frame mapping for image-edit API canvases."""
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


def ensure_fresh_image_output(output: Path) -> None:
    for path in (output, output.with_suffix(".api")):
        if path.exists() or path.is_symlink():
            raise ValueError(f"Image edit output already exists: {path}; use a fresh output_id")


@dataclass(frozen=True)
class CanvasMapping:
    source_size: tuple[int, int]
    canvas_size: tuple[int, int]
    content_box: tuple[int, int, int, int]

    def to_dict(self):
        return asdict(self)


def png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def prepare_canvas(path: Path, size: tuple[int, int]):
    with Image.open(path) as opened:
        source = ImageOps.exif_transpose(opened).convert("RGB")
    scale = min(size[0] / source.width, size[1] / source.height)
    width = min(size[0], max(1, round(source.width * scale)))
    height = min(size[1], max(1, round(source.height * scale)))
    left, top = (size[0] - width) // 2, (size[1] - height) // 2
    mapping = CanvasMapping(source.size, size, (left, top, left + width, top + height))
    canvas = Image.new("RGB", size, (44, 44, 44))
    canvas.paste(source.resize((width, height), Image.Resampling.LANCZOS), (left, top))
    return canvas, mapping


def prepare_mask(path: Path, mapping: CanvasMapping) -> Image.Image:
    with Image.open(path) as opened:
        mask = ImageOps.exif_transpose(opened)
        if mask.size != mapping.source_size:
            raise ValueError("API mask dimensions must match the EXIF-normalized source")
        if "A" not in mask.getbands():
            raise ValueError("API edit mask must have an alpha channel (transparent = edit)")
        mask = mask.convert("RGBA")
    left, top, right, bottom = mapping.content_box
    canvas = Image.new("RGBA", mapping.canvas_size, (255, 255, 255, 255))
    canvas.paste(mask.resize((right - left, bottom - top), Image.Resampling.NEAREST), (left, top))
    return canvas


def restore_canvas(image: Image.Image, mapping: CanvasMapping) -> Image.Image:
    width, height = mapping.canvas_size
    # Permit a uniformly resized canvas, not an unexplained reframing/crop.
    if abs(image.width * height - image.height * width) > max(width, height):
        raise ValueError(
            f"Image API returned {image.size}, incompatible with requested canvas "
            f"{mapping.canvas_size}; refusing to crop or stretch the result"
        )
    canvas = image.convert("RGB")
    if canvas.size != mapping.canvas_size:
        canvas = canvas.resize(mapping.canvas_size, Image.Resampling.LANCZOS)
    return canvas.crop(mapping.content_box).resize(mapping.source_size, Image.Resampling.LANCZOS)
