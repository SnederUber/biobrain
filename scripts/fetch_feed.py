#!/usr/bin/env python3
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "feed")
ALLOW = ("en.wikipedia.org", "api.open-meteo.com")
UA = "biobrain-curated-feed/0.1 (educational brain simulator; polite fetcher)"
SLOP = ("tiktok", "youtube.com/shorts", "instagram", "reels", "twitch", "snapchat", "threads.net", "x.com", "twitter.com", "reddit.com", "kwai", "triller")


def allowed(url):
    host = urllib.parse.urlparse(url).hostname or ""
    if any(s in host for s in SLOP):
        return False
    return host.endswith(ALLOW)


def get(url, timeout=15):
    if not allowed(url):
        raise ValueError("domain not on curated allow-list: " + url)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8")


def main():
    topics_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT_DIR, "topics.txt")
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    os.makedirs(OUT_DIR, exist_ok=True)
    items = []
    seen = set()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    with open(topics_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "|" not in line:
                continue
            topic, title = line.split("|", 1)
            rows.append((topic.strip(), title.strip()))
    if limit > 0:
        rows = rows[:limit]
    for i, (topic, title) in enumerate(rows):
        slug = title.replace(" ", "_")
        url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(slug, safe="")
        data = None
        for attempt in range(3):
            try:
                data = json.loads(get(url))
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 2:
                    time.sleep(2.5 * (attempt + 1))
                    continue
                print("skip", title, e, file=sys.stderr)
                break
            except Exception as e:
                print("skip", title, e, file=sys.stderr)
                break
        if data is None:
            continue
        extract = (data.get("extract") or "").strip().replace("\r", " ")
        src = (data.get("content_urls", {}).get("desktop", {}).get("page") or ("https://en.wikipedia.org/wiki/" + slug))
        if len(extract) < 80 or slug in seen:
            time.sleep(0.15)
            continue
        seen.add(slug)
        words = len(extract.split())
        items.append({
            "id": "wp_" + slug.lower(),
            "title": data.get("title") or title,
            "domain": "en.wikipedia.org",
            "url": src,
            "topic": topic,
            "extract": extract,
            "words": words,
            "reading_s": int(max(5, round(words / 3.3))),
            "fetched": now,
        })
        if len(items) % 10 == 0:
            print("fetched", len(items), flush=True)
        time.sleep(0.35)
    out = os.path.join(OUT_DIR, "curated.jsonl")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=True) + "\n")
    print("wrote", len(items), "curated items to", out)
    lat = os.environ.get("HOME_LAT", "52.52")
    lon = os.environ.get("HOME_LON", "13.405")
    wurl = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
            "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max&forecast_days=7&timezone=Europe%2FBerlin")
    try:
        w = json.loads(get(wurl))
        w["source"] = "open-meteo.com"
        w["fetched"] = now
        w["city"] = os.environ.get("HOME_CITY", "Berlin")
        with open(os.path.join(OUT_DIR, "weather.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(w, f, ensure_ascii=True)
        print("wrote weather.json current=", w.get("current"))
    except Exception as e:
        print("weather fetch skipped:", e, file=sys.stderr)


if __name__ == "__main__":
    main()
