"""Frames from record.js -> a GIF (#22). Nothing on the page is changed: the only edit
is the wait for the answer, cut to a few frames and labelled with its real length.

    uv run --with pillow python build_gif.py ../../docs/img/demo.gif [width]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

WAIT_FRAMES = 12  # frames kept from the wait, whatever its length
WAIT_MS = 450  # each shown this long
MAX_MS = 2500  # no other frame is held longer than this
LAST_MS = 4000


def label(img: Image.Image, text: str, font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> None:
    draw = ImageDraw.Draw(img)
    w = draw.textlength(text, font=font)
    x, y = img.width - w - 40, img.height - 64
    draw.rounded_rectangle((x - 16, y - 10, x + w + 16, y + 34), radius=10, fill=(30, 30, 30))
    draw.text((x, y), text, font=font, fill=(255, 255, 255))


def main(out: str, width: int) -> None:
    data = json.loads(Path("frames.json").read_text(encoding="utf-8"))
    frames = data["frames"]
    mins, secs = divmod(data["seconds"], 60)
    caption = f"Sped up: {mins} min {secs} s of searching, drafting and checking on a laptop CPU"
    font = ImageFont.load_default(size=22)

    wait = [i for i, f in enumerate(frames) if f["phase"] == "wait"]
    kept_wait = set(wait[:: max(1, len(wait) // WAIT_FRAMES)]) | set(wait[-2:])
    shown: list[list] = []  # [image, ms]
    for i, frame in enumerate(frames):
        waiting = frame["phase"] == "wait"
        if waiting and i not in kept_wait:
            continue
        following = frames[i + 1]["t"] if i + 1 < len(frames) else frame["t"]
        img = Image.open(frame["f"]).convert("RGB")
        if waiting:
            label(img, caption, font)
        ms = WAIT_MS if waiting else max(60, min(following - frame["t"], MAX_MS))
        if shown and ImageChops.difference(shown[-1][0], img).getbbox() is None:
            shown[-1][1] += ms  # unchanged screen: hold the previous frame
        else:
            shown.append([img, ms])
    shown[-1][1] = LAST_MS

    height = round(shown[0][0].height * width / shown[0][0].width)
    small = [
        img.resize((width, height), Image.Resampling.LANCZOS).quantize(
            colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
        for img, _ in shown
    ]
    small[0].save(out, save_all=True, append_images=small[1:], loop=0, optimize=True,
                  duration=[ms for _, ms in shown], disposal=1)  # fmt: skip
    size = Path(out).stat().st_size / 1e6
    print(f"{len(shown)} frames, {size:.2f} MB, {sum(ms for _, ms in shown) / 1000:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 960)
