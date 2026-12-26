"""Photo preparation: find the face, cut the person out, level the eyes, crop to a centred square.

Outputs in `out_dir`:
  person.png    RGBA, OUT_SIZE², the backends' input
  parts.png     person-part labels in the same frame (see face.PARTS)
  source.jpg    the photo itself (upright, at most SOURCE_SIDE): the face texture's colour source
  face.json     landmarks in the output frame, head pose, the source->output transform, warnings
  preview.jpg   original | result | parts + landmarks
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from scipy import ndimage

from . import geometry
from .face import FACE_OVAL, PARTS, detect_face, detect_face_zoomed, part_labels
from .glasses import find_glasses, take_off
from .mask import ACCESSORIES, hat_as_hair, isolate_person, relabel_hair, settle_hairline
from .matting import matte

OUT_SIZE = 1024
CHIN = 152
FILL = 0.9                       # the person's longer side covers this share of the square
MAX_INPUT_SIDE = 2048
SOURCE_SIDE = 4096               # the face texture reads colour from the photo at up to this size
MIN_FACE_PX = 120                # in the input photo
MAX_YAW, MAX_PITCH = 20.0, 20.0  # degrees
FULL_BODY_FACES = 5.5            # person taller than this many face heights: a full-body shot


class PrepError(RuntimeError):
    pass


@dataclass
class PrepResult:
    out_dir: str
    roll_deg: float
    yaw_deg: float
    pitch_deg: float
    face_px: float
    removed_fraction: float
    warnings: list[str] = field(default_factory=list)


def load_image(path: str | Path, max_side: int = MAX_INPUT_SIDE) -> Image.Image:
    try:
        img = ImageOps.exif_transpose(Image.open(path))
    except UnidentifiedImageError as e:
        raise PrepError(f"{Path(path).name} is not an image this program can read. Save it as JPEG or PNG first "
                        "(iPhone photos are often HEIC).") from e
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):   # 16/32-bit greyscale: convert("RGB") would clip to white
        a = np.asarray(img, np.float64)
        img = Image.fromarray((a * (255.0 / max(a.max(), 1.0))).round().astype(np.uint8), "L")
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")           # transparent cut-outs go on light grey, not black
        bg = Image.new("RGBA", rgba.size, (200, 200, 200, 255))
        img = Image.alpha_composite(bg, rgba)
    img = img.convert("RGB")
    if max(img.size) > max_side:
        k = max_side / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    return img


def _warp(arr_img: Image.Image, M: np.ndarray, size: int, resample) -> Image.Image:
    return arr_img.transform((size, size), Image.AFFINE, geometry.pil_coeffs(M), resample=resample)


DARK_FACE = 0.35             # linear brightness of the face's skin under which a photo may be a dark one


def relight(img: Image.Image, light: float) -> Image.Image:
    """A photo taken in the shade, `light` times brighter: dark tones by the full factor, white stays white, hues
    keep."""
    if light == 1:
        return img
    a = np.asarray(img.convert("RGB"), np.float32) / 255
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    lin *= (light / (1 + (light - 1) * lin.max(-1, keepdims=True)))
    a = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-6) ** (1 / 2.4) - 0.055)
    return Image.fromarray((a.clip(0, 1) * 255 + 0.5).astype(np.uint8))


SKIN_POINTS = [205, 425, 50, 280, 151, 9, 195]      # cheeks, forehead, bridge of the nose
SKIN_BLUE, SKIN_RED = 0.72, (1.3, 1.6)               # blue and red against green of skin in white light, linear
SKIN_LABELS = (2, 3)                                 # body skin, face
HAIR_LABEL = 1
CAST_STRENGTH = 0.9
NECK_DETAIL = 0.35                                   # share of the neck's fine shading that is kept


def _linear(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("RGB"), np.float32) / 255
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def colour_cast(img: Image.Image, landmarks: np.ndarray, labels: np.ndarray) -> np.ndarray | None:
    """(H, W, 3) factors in linear light that take coloured light off a photo, or None where the light is fine. No
    skin, pale or dark, has more blue than green: where the face has, a stage or a neon sign lit it.

    Such light seldom has one colour, so skin is brought to skin's usual hue place by place, its brightness and detail
    kept. Of the rest nobody knows the true colour; only the blue that exceeds red and green is taken back,
    with most of any faint tint, and purple out of hair."""
    from scipy import ndimage

    at = landmarks[SKIN_POINTS, :2].round().astype(int)
    lin = _linear(img)
    width = float(np.ptp(landmarks[:468, 0]))
    r = max(1, round(width / 40))
    h, w = lin.shape[:2]
    spots = np.stack([lin[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].reshape(-1, 3).mean(0)
                      for x, y in np.c_[at[:, 0].clip(0, w - 1), at[:, 1].clip(0, h - 1)]])
    red, green, blue = np.median(spots, 0)
    if blue <= 1.02 * green:
        return None
    skin = np.isin(labels, SKIN_LABELS)
    base = lin + 0.004
    read = (skin & (lin.max(-1) > 0.01)).astype(np.float32)
    share = ndimage.gaussian_filter(read, 0.07 * width) + 1e-6
    aim = np.log([np.clip(red / green, *SKIN_RED), SKIN_BLUE])
    gain = np.ones_like(lin)
    for c, to in zip((0, 2), aim, strict=True):
        hue = np.log(base[..., c] / base[..., 1]).clip(-1.5, 1.5)
        gain[..., c] = np.exp(CAST_STRENGTH * (to - ndimage.gaussian_filter(hue * read, 0.07 * width) / share))
    grey = np.array([0.2126, 0.7152, 0.0722], np.float32)
    gain *= ((base @ grey) / ((base * gain) @ grey))[..., None]
    rest = np.ones_like(lin)
    rest[..., 2] = np.minimum(1, (1.1 * base[..., :2].max(-1) / base[..., 2])) ** CAST_STRENGTH
    # a faint colour is then more likely the light's than the cloth's; a strong one is the cloth's own
    now = base * rest
    top = now.max(-1)
    faint = np.clip((0.75 - (top - now.min(-1)) / top) / 0.3, 0, 1)[..., None]
    flat = (now @ grey)[..., None]
    rest *= (flat + (now - flat) * (1 - 0.8 * faint)) / now
    hair = labels == HAIR_LABEL                           # never purple by itself: brown or black at most
    for c, most in ((0, 1.5), (2, 0.9)):
        rest[hair, c] = np.minimum(1, most * base[hair, 1] / base[hair, c]) ** CAST_STRENGTH
    edge = ndimage.gaussian_filter(skin.astype(np.float32), max(0.012 * width, 0.7))[..., None]
    return gain * edge + rest * (1 - edge)


def uncast(img: Image.Image, gain: np.ndarray | None) -> Image.Image:
    """A photo with the factors of colour_cast applied, at whatever size it has."""
    if gain is None:
        return img
    if gain.shape[1::-1] != img.size:
        gain = np.stack([np.asarray(Image.fromarray(gain[..., c].astype(np.float32)).resize(img.size, Image.BILINEAR))
                         for c in range(3)], -1)
    lin = _linear(img) * gain
    lin /= np.maximum(lin.max(-1, keepdims=True), 1)
    a = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-6) ** (1 / 2.4) - 0.055)
    return Image.fromarray((a.clip(0, 1) * 255 + 0.5).astype(np.uint8))


def calm_neck(img: Image.Image, labels: np.ndarray, landmarks: np.ndarray) -> Image.Image:
    """The neck's skin without the blotches a compressed photo has and with softer cords and folds: lit again on the
    avatar, these read as lines drawn on it. What stands out clearly (a necklace) stays."""
    from scipy import ndimage

    x, y = landmarks[:468, 0], landmarks[:468, 1]
    w, h = float(np.ptp(x)), float(np.ptp(y))
    yy, xx = np.indices(labels.shape)
    skin = ((labels == SKIN_LABELS[0]) & (yy > y.max() - 0.15 * h) & (yy < y.max() + 1.1 * h)
            & (np.abs(xx - x.mean()) < 1.6 * w))
    if skin.sum() < 50:
        return img.copy()
    a = np.asarray(img.convert("RGB"), np.float32) / 255
    light = a @ np.array([0.299, 0.587, 0.114], np.float32)
    inner = ndimage.binary_erosion(skin, iterations=max(1, round(0.015 * w))).astype(np.float32)

    def blur(v, s):
        return ndimage.gaussian_filter(v * inner, s) / (ndimage.gaussian_filter(inner, s) + 1e-4)

    base = blur(light, 0.07 * w)
    detail = light - base
    clear = ndimage.gaussian_filter(np.clip((np.abs(detail) - 0.12) / 0.08, 0, 1), 0.01 * w)
    tint = np.stack([blur(a[..., c] - light, 0.12 * w) for c in range(3)], -1)
    calm = (base + NECK_DETAIL * detail)[..., None] + tint
    k = (ndimage.gaussian_filter(inner, 0.012 * w) * inner * (1 - clear.clip(0, 1)))[..., None]
    return Image.fromarray(((a * (1 - k) + calm * k).clip(0, 1) * 255 + 0.5).astype(np.uint8))


def face_light(img: Image.Image, landmarks: np.ndarray) -> float:
    """Linear brightness of the skin on forehead, cheeks and nose."""
    at = landmarks[SKIN_POINTS, :2].round().astype(int)
    a = np.asarray(img.convert("RGB"), np.float32) / 255
    a = a[at[:, 1].clip(0, img.height - 1), at[:, 0].clip(0, img.width - 1)]
    return float(np.median(((a + 0.055) / 1.055) ** 2.4 @ [0.2126, 0.7152, 0.0722]))


def prepare(image: str | Path, out_dir: str | Path, out_size: int = OUT_SIZE, light: float = 1.0,
            face_photo: str | Path | None = None) -> PrepResult:
    """`light`: how much brighter than the photo the avatar's colours are (see relight). `face_photo`: another photo of
    the same person that shows the face better."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if face_photo is not None:
        from .borrow import borrow_face

        image = borrow_face(image, face_photo, out / "with_face.png")
    img = load_image(image)
    warnings: list[str] = []

    face = detect_face(img)
    alpha = None
    if face is None:                         # small face in a full-body shot: look again in the head region
        alpha = matte(img)
        face = detect_face_zoomed(img, alpha)
    if face is None:
        raise PrepError("no face found: use a photo where one face is clearly visible")
    if face.n_faces > 1:
        warnings.append(f"{face.n_faces} faces found; using the largest")
    if face.width < MIN_FACE_PX:
        warnings.append(f"face is small ({face.width:.0f} px wide); a closer or sharper photo gives better detail")
    if light == 1 and face_light(img, face.landmarks) < DARK_FACE:
        warnings.append("the face is rather dark in the photo; if it was taken in the shade, --light 2 brightens it")
    yaw, pitch, _ = geometry.angles_from_matrix(face.pose)
    if abs(yaw) > MAX_YAW or abs(pitch) > MAX_PITCH:
        warnings.append(f"head is turned (yaw {yaw:.0f}°, pitch {pitch:.0f}°); a frontal photo works best")

    labels = relabel_hair(part_labels(img), np.asarray(img.convert("RGB"), np.float32) / 255,
                          float(face.landmarks[CHIN, 1]))
    cast = colour_cast(img, face.landmarks, labels)
    if cast is not None:
        warnings.append("coloured light on the face was taken off; daylight or a white lamp gives truer colours")
    m = isolate_person(matte(img) if alpha is None else alpha, labels, face.box, margin_px=max(img.size) / 128)
    if not m.person_found:
        warnings.append("person segmentation failed; kept the whole matte")
    labels, hat = hat_as_hair(labels, m.alpha > 0.5, face.box)
    oval = face.landmarks[FACE_OVAL, :2].round().astype(int)
    oval[:, 0] = oval[:, 0].clip(0, img.width - 1)
    oval[:, 1] = oval[:, 1].clip(0, img.height - 1)
    if (m.alpha[oval[:, 1], oval[:, 0]] < 0.5).mean() > 0.15:
        warnings.append("part of the face outline is hidden or cut off (hand, object, image edge?)")

    # level the eyes, then a centred square around the person
    eye_l, eye_r = face.eyes_image_order()
    roll = geometry.eye_roll(eye_l, eye_r)
    R = geometry.rotation_about(face.center, -roll)
    ys, xs = np.nonzero(m.alpha > 0.5)
    if len(xs) == 0:
        raise PrepError("could not separate the person from the background")
    step = max(1, len(xs) // 200000)
    p = geometry.apply(R, np.c_[xs[::step], ys[::step]])
    bbox = (*p.min(0), *p.max(0))
    M = geometry.crop_matrix(*geometry.square_crop(bbox, FILL), out_size) @ R

    rgb = _warp(relight(uncast(img, cast), light), M, out_size, Image.BICUBIC)
    a = _warp(Image.fromarray(m.alpha, "F"), M, out_size, Image.BILINEAR)
    a8 = Image.fromarray((np.asarray(a).clip(0, 1) * 255 + 0.5).astype(np.uint8), "L")
    lab = _warp(Image.fromarray(labels), M, out_size, Image.NEAREST)
    # framing: a bust is ~3 face heights tall, a standing person ~7.5
    face_h = float(np.ptp(face.landmarks[FACE_OVAL, 1]))
    lab = np.where(np.asarray(a8) > 0, np.asarray(lab), 0).astype(np.uint8)
    lab = settle_hairline(np.asarray(rgb), lab, face_h * math.sqrt(abs(np.linalg.det(M[:2, :2]))))
    seen = np.asarray(rgb, np.float32) / 255
    glasses = find_glasses(seen, lab, geometry.apply(M, face.landmarks))
    if glasses is not None and glasses.hides_eyes:
        warnings.append("dark glasses hide the eyes; a photo without them gives the real face")
        glasses = None
    if glasses is not None:                  # off the skin; rig/glasses.py builds them again as an object
        bare = take_off(seen, glasses.mask, glasses.dirty)
        rgb = Image.fromarray((bare * 255 + 0.5).astype(np.uint8))
        _, (iy, ix) = ndimage.distance_transform_edt(glasses.mask | (lab == ACCESSORIES), return_indices=True)
        lab = np.where(glasses.mask, lab[iy, ix], lab)
    (out / "glasses.json").unlink(missing_ok=True)
    if glasses is not None:
        (out / "glasses.json").write_text(json.dumps(glasses.to_dict()))
    lab = Image.fromarray(lab, "L")
    lab.save(out / "parts.png")
    person = calm_neck(rgb, np.asarray(lab), geometry.apply(M, face.landmarks))
    person.putalpha(a8)
    person.save(out / "person.png")

    framing = "full" if (bbox[3] - bbox[1]) > FULL_BODY_FACES * face_h else "bust"

    source = load_image(image, max_side=SOURCE_SIDE) if max(img.size) >= MAX_INPUT_SIDE else img
    source_light = relight(uncast(source, cast), light)
    if glasses is not None:
        source_light = _patched(source_light, bare, glasses.mask, M, source.width / img.width)
    source_light.save(out / "source.jpg", quality=95)

    lm = face.landmarks.copy()
    k = math.sqrt(abs(np.linalg.det(M[:2, :2])))
    lm[:, :2] = geometry.apply(M, lm)
    lm[:, 2] *= k
    pose = None
    if framing == "full":                    # joints for the full-body skeleton, in the output frame
        from .body import detect_pose, pose_warnings

        pose = detect_pose(rgb)
        if pose is None:
            warnings.append("no body pose found; the avatar gets a bust rig")
        else:
            warnings += pose_warnings(pose, np.asarray(a8, np.float32) / 255)
    res = PrepResult(str(out), math.degrees(roll), yaw, pitch, face.width, m.removed_fraction, warnings)
    meta = {
        "source": str(Path(image).name), "source_size": list(img.size), "size": out_size,
        "transform": M.tolist(), "landmarks": lm.round(2).tolist(), "parts": PARTS, "framing": framing, "light": light,
        "coloured_light": cast is not None, "hat": hat,
        "source_scale": source.width / img.width, "pose": pose, **asdict(res),
    }
    meta.pop("out_dir")
    (out / "face.json").write_text(json.dumps(meta, indent=1))
    preview(img, person, lab, lm).save(out / "preview.jpg", quality=88)
    return res


def _patched(source: Image.Image, bare: np.ndarray, mask: np.ndarray, M: np.ndarray, scale: float) -> Image.Image:
    """The full-resolution photo with `mask` (in person.png's frame) taken from `bare`, a picture in that frame."""
    a = np.asarray(source, np.float32) / 255
    ys, xs = np.nonzero(mask)
    corners = np.array([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.min(), ys.max()], [xs.max(), ys.max()]], float)
    q = geometry.apply(np.linalg.inv(M), corners) * scale
    (x0, y0), (x1, y1) = np.floor(q.min(0)).astype(int) - 3, np.ceil(q.max(0)).astype(int) + 4
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, source.width), min(y1, source.height)
    y, x = np.mgrid[y0:y1, x0:x1]
    uv = geometry.apply(M, np.c_[x.ravel(), y.ravel()] / scale)
    at = [uv[:, 1], uv[:, 0]]
    w = ndimage.map_coordinates(ndimage.gaussian_filter(mask.astype(np.float32), 0.7), at, order=1).reshape(x.shape)
    w = np.clip(2 * w, 0, 1)[..., None]
    c = np.stack([ndimage.map_coordinates(bare[..., k], at, order=1) for k in range(3)], -1).reshape(*x.shape, 3)
    a = a.copy()
    a[y0:y1, x0:x1] = a[y0:y1, x0:x1] * (1 - w) + c * w
    return Image.fromarray((a.clip(0, 1) * 255 + 0.5).astype(np.uint8))


PART_COLORS = {1: (120, 60, 20), 2: (240, 170, 140), 3: (255, 210, 120), 4: (70, 110, 220), 5: (200, 60, 200)}


def checker(size: tuple[int, int], cell: int = 16) -> Image.Image:
    y, x = np.indices((size[1], size[0]))
    c = np.where(((x // cell) + (y // cell)) % 2 == 0, 225, 190).astype(np.uint8)
    return Image.fromarray(np.dstack([c, c, c]), "RGB")


def preview(src: Image.Image, person: Image.Image, lab: Image.Image, lm: np.ndarray, h: int = 512) -> Image.Image:
    a = src.resize((round(src.width * h / src.height), h), Image.LANCZOS)
    b = checker(person.size)
    b.paste(person, (0, 0), person)
    c = Image.new("RGB", person.size, (128, 128, 128))
    c.paste(person, (0, 0), person)
    L = np.asarray(lab)
    tint = np.zeros((*L.shape, 3), np.uint8)
    for k, col in PART_COLORS.items():
        tint[L == k] = col
    c = Image.blend(c, Image.fromarray(tint), 0.45)
    d = ImageDraw.Draw(c)
    for x, y in lm[::3, :2]:
        d.point((float(x), float(y)), fill=(0, 255, 0))
    for x, y in lm[FACE_OVAL + [FACE_OVAL[0]], :2]:
        d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(0, 255, 0))
    b, c = (im.resize((h, h), Image.LANCZOS) for im in (b, c))
    sheet = Image.new("RGB", (a.width + 2 * h + 16, h), (255, 255, 255))
    for x, im in ((0, a), (a.width + 8, b), (a.width + h + 16, c)):
        sheet.paste(im, (x, 0))
    return sheet
