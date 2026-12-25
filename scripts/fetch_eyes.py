#!/usr/bin/env python3
import io
import json
import os
import re
import struct
import sys
import time
import urllib.parse
import urllib.request
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "eyes")
UA = "biobrain-eyes/0.1 (curated educational image fetcher)"
ALLOW = ("en.wikipedia.org", "upload.wikimedia.org", "thumb.wikimedia.org")

TOPICS = [
    ("Photosynthesis", "plant"), ("Leaf", "plant"), ("Tree", "plant"), ("Flower", "plant"),
    ("Sunflower", "plant"), ("Bee", "insect"), ("Dog", "animal"), ("Cat", "animal"),
    ("Human eye", "face"), ("Face", "face"), ("Apple", "food"), ("Bread", "food"),
    ("Coffee", "food"), ("Cupcake", "food"), ("Cheese", "food"), ("Tea", "food"),
    ("Car", "vehicle"), ("Bicycle", "vehicle"), ("Bus", "vehicle"), ("Train", "vehicle"),
    ("Laptop", "screen"), ("Computer monitor", "screen"), ("Smartphone", "screen"),
    ("Moon", "sky"), ("Cloud", "sky"), ("Sunset", "sky"), ("Mountain", "landscape"),
    ("Beach", "landscape"), ("River", "landscape"), ("Forest", "landscape"), ("Snow", "landscape"),
    ("House", "building"), ("Bridge", "building"), ("Church (building)", "building"),
    ("Book", "object"), ("Guitar", "object"), ("Piano", "object"), ("Clock", "object"),
    ("Chair", "object"), ("Candle", "object"), ("Umbrella", "object"), ("Bicycle wheel", "object"),
    ("Berlin", "city"), ("Street", "city"), ("Café", "city"),
]


def allowed(url):
    h = urllib.parse.urlparse(url).hostname or ""
    return any(h == a or h.endswith("." + a) for a in ALLOW)


def get(url, timeout=20):
    if not allowed(url):
        raise ValueError("host not allow-listed: " + url)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not png")
    pos = 8
    idat = b""
    w = h = bit = ctype = 0
    plte = None
    while pos < len(data):
        ln, typ = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bit, ctype, _, _, il = struct.unpack(">IIBBBBB", chunk)
            if il != 0:
                raise ValueError("interlaced unsupported")
        elif typ == b"PLTE":
            plte = chunk
        elif typ == b"IDAT":
            idat += chunk
        elif typ == b"IEND":
            break
    raw = zlib.decompress(idat)
    ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    if bit not in (8,):
        raise ValueError("bit depth unsupported %d" % bit)
    stride = w * ch
    out = bytearray(h * stride)
    prev = bytearray(stride)
    p = 0
    for y in range(h):
        f = raw[p]
        p += 1
        line = bytearray(raw[p:p + stride])
        p += stride
        if f == 1:
            for i in range(ch, stride):
                line[i] = (line[i] + line[i - ch]) & 255
        elif f == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif f == 3:
            for i in range(stride):
                left = line[i - ch] if i >= ch else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif f == 4:
            for i in range(stride):
                left = line[i - ch] if i >= ch else 0
                up = prev[i]
                ul = prev[i - ch] if i >= ch else 0
                line[i] = (line[i] + paeth(left, up, ul)) & 255
        out[y * stride:(y + 1) * stride] = line
        prev = line
    rgb = bytearray(w * h * 3)
    for i in range(w * h):
        if ctype == 2:
            rgb[i * 3:i * 3 + 3] = out[i * 3:i * 3 + 3]
        elif ctype == 6:
            rgb[i * 3:i * 3 + 3] = out[i * 4:i * 4 + 3]
        elif ctype == 0:
            v = out[i]
            rgb[i * 3:i * 3 + 3] = bytes((v, v, v))
        elif ctype == 4:
            v = out[i * 2]
            rgb[i * 3:i * 3 + 3] = bytes((v, v, v))
        elif ctype == 3:
            idx = out[i] * 3
            rgb[i * 3:i * 3 + 3] = plte[idx:idx + 3]
    return w, h, rgb


def to_ppm(img, size):
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(img)).convert("RGB").resize((size, size), Image.BILINEAR)
        return im.tobytes()
    except Exception:
        w, h, rgb = decode_png(img)
        out = bytearray(size * size * 3)
        for y in range(size):
            sy = min(h - 1, y * h // size)
            for x in range(size):
                sx = min(w - 1, x * w // size)
                si = (sy * w + sx) * 3
                di = (y * size + x) * 3
                out[di:di + 3] = rgb[si:si + 3]
        return bytes(out)


def main():
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    os.makedirs(OUT, exist_ok=True)
    manifest = []
    n = 0
    for title, label in TOPICS:
        if n >= limit:
            break
        slug = title.replace(" ", "_")
        url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(slug, safe="")
        try:
            try:
                meta = json.loads(get(url))
            except Exception:
                time.sleep(1.5)
                meta = json.loads(get(url))
        except Exception as e:
            print("skip summary", title, e, file=sys.stderr)
            continue
        thumb = (meta.get("thumbnail") or {}).get("source")
        if not thumb:
            print("skip no thumb", title, file=sys.stderr)
            continue
        import re
        big = re.sub(r"/\d+px-", "/640px-", thumb)
        data = None
        for u in (big, thumb):
            try:
                data = get(u)
                break
            except Exception as e:
                time.sleep(1.0)
        if data is None:
            print("skip img", title, file=sys.stderr)
            continue
        try:
            rgb = to_ppm(data, size)
        except Exception as e:
            print("skip decode", title, e, file=sys.stderr)
            continue
        clean = re.sub(r"[^a-z0-9_]", "", slug.lower())[:24]
        name = "eye_%03d_%s.ppm" % (n, clean or "img")
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(("P6\n%d %d\n255\n" % (size, size)).encode("ascii"))
            f.write(rgb)
        manifest.append({"file": name, "label": label, "title": meta.get("title", title),
                         "source": "en.wikipedia.org", "url": (meta.get("content_urls", {}).get("desktop", {}).get("page") or ""),
                         "size": size})
        n += 1
        if n % 10 == 0:
            print("fetched", n, flush=True)
        time.sleep(0.25)
    with open(os.path.join(OUT, "manifest.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=True) + "\n")
    print("wrote", len(manifest), "images to", OUT)


if __name__ == "__main__":
    main()
