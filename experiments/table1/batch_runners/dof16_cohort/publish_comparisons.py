"""[Table 1 left, DoF16 batch] Compose the English real-scene and object plates from matched renders."""

from functools import lru_cache
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw, ImageFont


INK = "#192731"
BORDER = "#d5dfe4"
CROP_MARK = "#14788b"
FONT_ROOTS = (Path(os.environ.get("SCPS_FONT_DIR", "/mnt/c/Windows/Fonts")), Path("C:/Windows/Fonts"))
REFERENCE = "Thin-lens Reference"
DOF_METHODS = ("Official DOF-GS", "Official DoF-Gaussian", "Ours", REFERENCE)
ALL_METHODS = ("3DGS", "GPS", *DOF_METHODS)


@lru_cache(maxsize=None)
def font(name, size):
    for directory in FONT_ROOTS:
        path = directory / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.truetype(name, size)


def view_name(name):
    label = " ".join(name.replace("_", " ").split())
    if not label or not label.isascii():
        raise ValueError(f"Expected an English scene name, got {name!r}")
    return label


def wrapped_label(label, label_font, available_width):
    words = label.split()
    lines = [words[0]]
    for word in words[1:]:
        combined = f"{lines[-1]} {word}"
        if label_font.getlength(combined) <= available_width:
            lines[-1] = combined
        else:
            lines.append(word)
    return "\n".join(lines)


def ordered_methods(rows, allowed):
    methods = tuple(rows[0]["images"])
    if methods not in allowed or any(tuple(row["images"]) != methods for row in rows):
        raise ValueError(f"Rows must have identical method columns in experiment order, got {methods}.")
    return methods


def load_image(path, size):
    with Image.open(path) as source:
        if source.size != size:
            raise ValueError(f"Expected {size} for {path}, got {source.size}.")
        return source.convert("RGB")


def save_figure(canvas, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".part.png", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        canvas.save(temporary, format="PNG", optimize=True)
        with Image.open(temporary) as result:
            if result.size != canvas.size:
                raise ValueError(f"Figure dimensions changed while saving {destination}.")
            result.verify()
        os.link(temporary, destination)
    finally:
        temporary.unlink()
    return destination


def publish_real(scene, rows, destination):
    """Write a three-view plate. Each row has camera_index and ordered images."""
    if len(rows) != 3 or len({row["camera_index"] for row in rows}) != 3:
        raise ValueError("A real-scene plate requires three distinct cameras.")
    methods = ordered_methods(rows, (ALL_METHODS, DOF_METHODS))
    scene_label = view_name(scene)
    tile, gap, left, top, bottom = 488, 14, 158, 63, 20
    sizes = []
    for row in rows:
        with Image.open(row["images"][REFERENCE]) as reference:
            sizes.append(reference.size)
    heights = [round(tile * height / width) for width, height in sizes]
    canvas = Image.new("RGB", (left + len(methods) * (tile + gap) - gap + 22,
                               top + sum(heights) + (len(rows) - 1) * gap + bottom), "white")
    draw = ImageDraw.Draw(canvas)
    header = font("arialbd.ttf", 22)
    meta = font("arial.ttf", 15)
    labels = {"Ours": "Ours · 64 frames", REFERENCE: "Thin-lens Reference · 256 samples"}
    for column, method in enumerate(methods):
        x = left + column * (tile + gap)
        draw.text((x + tile / 2, 35), labels.get(method, method), font=header, fill=INK, anchor="mm")

    y = top
    for row, size, height in zip(rows, sizes, heights):
        center = y + height / 2
        draw.text((20, center - 18), f"c{row['camera_index']:03d}", font=header, fill=INK, anchor="lm")
        draw.multiline_text((20, center + 1), wrapped_label(scene_label, meta, left - 32),
                            font=meta, fill=INK, spacing=2)
        for column, method in enumerate(methods):
            image = load_image(row["images"][method], size).resize((tile, height), Image.Resampling.LANCZOS)
            canvas.paste(image, (left + column * (tile + gap), y))
        y += height + gap
    return save_figure(canvas, destination)


def crop_box(box, size):
    x0, y0, x1, y1 = box
    width, height = size
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Crop {box} falls outside {size}.")
    return x0, y0, x1, y1


def paste_crop(canvas, draw, image, position, tile_size, rectangle, marked=None):
    x, y = position
    width, height = tile_size
    draw.rectangle((x, y, x + width - 1, y + height - 1), outline=BORDER)
    panel = image.crop(rectangle)
    panel.thumbnail((width - 10, height - 10), Image.Resampling.LANCZOS)
    px, py = x + (width - panel.width) // 2, y + (height - panel.height) // 2
    canvas.paste(panel, (px, py))
    if marked is not None:
        sx = panel.width / (rectangle[2] - rectangle[0])
        sy = panel.height / (rectangle[3] - rectangle[1])
        box = (px + (marked[0] - rectangle[0]) * sx, py + (marked[1] - rectangle[1]) * sy,
               px + (marked[2] - rectangle[0]) * sx, py + (marked[3] - rectangle[1]) * sy)
        draw.rectangle(tuple(round(value) for value in box), outline=CROP_MARK, width=2)


def publish_objects(rows, destination):
    """Write up to seven object rows with matching full and detail regions."""
    if not 1 <= len(rows) <= 7 or len({row["name"] for row in rows}) != len(rows):
        raise ValueError("An object plate requires one to seven distinct objects.")
    methods = ordered_methods(rows, (ALL_METHODS,))
    left, top, tile, height = 166, 74, 252, 243
    inner, outer, gap = 6, 13, 8
    step = 2 * tile + inner + outer
    canvas = Image.new("RGB", (left + len(methods) * step - outer + 18,
                               top + len(rows) * (height + gap) - gap + 16), "white")
    draw = ImageDraw.Draw(canvas)
    label_font = font("times.ttf", 24)
    for column, method in enumerate(methods):
        x = left + column * step
        header = "Ours · 64 frames · seed 17" if method == "Ours" else method
        header_font = font("timesbd.ttf" if method == "Ours" else "times.ttf", 28)
        draw.text((x + (2 * tile + inner) / 2, 23), header, font=header_font, fill=INK, anchor="mm")
        for shift, caption in ((0, "Full"), (tile + inner, "Crop")):
            draw.text((x + shift + tile / 2, 54), caption, font=font("times.ttf", 19),
                      fill="#4e626b", anchor="mm")
    for index, row in enumerate(rows):
        y = top + index * (height + gap)
        label = wrapped_label(view_name(row["name"]), label_font, left - 36)
        line_height = sum(label_font.getmetrics()) + 3
        draw.multiline_text((18, y + (height - line_height * len(label.splitlines())) / 2), label,
                            font=label_font, fill=INK, spacing=3)
        images = row["images"]
        with Image.open(images[REFERENCE]) as ref:
            size = ref.size
        framing = crop_box(row.get("framing_xyxy") or (0, 0, *size), size)
        crop = crop_box(row["crop_xyxy"], size)
        if not (framing[0] <= crop[0] < crop[2] <= framing[2] and framing[1] <= crop[1] < crop[3] <= framing[3]):
            raise ValueError(f"Detail crop must fit within {row['name']}'s framed view.")
        for column, method in enumerate(methods):
            image = load_image(images[method], size)
            x = left + column * step
            paste_crop(canvas, draw, image, (x, y), (tile, height), framing, crop)
            paste_crop(canvas, draw, image, (x + tile + inner, y), (tile, height), crop)
    return save_figure(canvas, destination)
