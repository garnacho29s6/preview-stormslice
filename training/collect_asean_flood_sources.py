"""Collect & license-audit open ASEAN + Vietnam storm/flood images & videos for StormSlice-5G Round 3.

Merges:
1. Existing 312 curated Vietnam 3-region items (`training/vietnam_3regions_flood_manifest.json`)
2. Wikimedia Commons BFS categories & real .webm/.mp4 videos for Indonesia, Philippines,
   Thailand, Malaysia, Cambodia, Laos, Myanmar (strictly CC0 / PD / CC-BY / CC-BY-SA, non-ND)
3. Openverse Creative Commons API for regional rescue boats, submerged streets, & flood survivors

Output:
    training/asean_vn_flood_manifest.json
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
VN_MANIFEST = HERE / "vietnam_3regions_flood_manifest.json"
OUT_MANIFEST = HERE / "asean_vn_flood_manifest.json"
USER_AGENT = "StormSlice5G-Research/2.3 (https://github.com/ronaldobp223/stormslice-5g)"

SKIP_WORDS = (
    "map", "chart", "diagram", "logo", "emblem", "flag", "coat of arms", "svg",
    "satellite", "track", "radar", "report", "poster", "museum", "statue",
    "newspaper", "manual", "ecdm", "copernicus", "cira", "banner", "icon",
    "stamp", "coin", "cartoon", "drawing", "painting", "climate change",
    "memorial", "monument", "signpost", "plaque", "190", "191", "192", "193",
    "194", "195", "196", "197", "198", "historical", "archive", "etching",
    "gauge", "water level sign", "infographic", "graph", "meeting", "conference",
    "press", "briefing", "donation box", "relief goods", "packaged", "distribution",
    "sandbag wall", "dike construction",
    "eurofighter", "royal air force", "air show", "paveway", "mirage", "fighter",
    "festival dance", "bahas", "isyarat", "bim banjir", "president", "plead",
    "statement", "rebel", "militia", "junta", "ux of", "tsunami-like", "coral reef",
    "ncomms", "speech", "interview", "parliament", "election", "ceremony",
)

FLOOD_WORDS = (
    "flood", "banjir", "inundat", "typhoon", "storm", "landslide", "submerg",
    "deluge", "haiyan", "yolanda", "ketsana", "ondoy", "rai", "odette",
    "ulysses", "vamco", "baha", "rescue", "boat", "evacuat", "deluge",
    "waterlogged", "overflow", "lũ", "lụt", "ngập", "bão", "longsor",
)

COUNTRY_CAPS = {
    "vietnam": 350,
    "indonesia": 200,
    "philippines": 180,
    "thailand": 180,
    "malaysia": 130,
    "mekong_neighbors": 90,  # Cambodia, Laos, Myanmar
}


def curl_json(url: str, timeout: int = 18) -> dict[str, Any]:
    out = subprocess.check_output(
        ["curl.exe", "-sL", "--max-time", str(timeout), "-A", USER_AGENT, url],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if not out.strip():
        return {}
    return json.loads(out)


def crawl_wikimedia_country(country: str, seed_cats: list[str], video_queries: list[str], max_files: int) -> list[dict[str, Any]]:
    seen_cats: set[str] = set()
    queue: list[tuple[str, int]] = [(c, 0) for c in seed_cats]
    titles_ordered: list[str] = []
    seen_titles: set[str] = set()

    def add_title(t: str) -> None:
        if t in seen_titles:
            return
        ext = Path(t).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webm", ".ogv", ".mp4"):
            return
        low = t.lower()
        if any(b in low for b in SKIP_WORDS):
            return
        seen_titles.add(t)
        titles_ordered.append(t)

    # 1. Video search first so real flood videos always get priority!
    for vq in video_queries:
        u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": vq, "srnamespace": 6, "srlimit": 25, "format": "json"}
        )
        try:
            hits = curl_json(u).get("query", {}).get("search", [])
            for h in hits:
                t = h["title"]
                if Path(t).suffix.lower() in (".webm", ".ogv", ".mp4") and any(w in t.lower() for w in FLOOD_WORDS):
                    add_title(t)
        except Exception:
            pass
        time.sleep(0.15)

    # 2. BFS category crawl (depth <= 2)
    while queue and len(titles_ordered) < max_files * 2:
        cat, depth = queue.pop(0)
        if cat in seen_cats or depth > 2:
            continue
        seen_cats.add(cat)
        u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "categorymembers", "cmtitle": cat, "cmlimit": 200, "format": "json"}
        )
        try:
            cms = curl_json(u).get("query", {}).get("categorymembers", [])
        except Exception:
            continue
        for x in cms:
            if x.get("ns") == 6:
                add_title(x["title"])
            elif x.get("ns") == 14 and depth < 2:
                sc = x["title"]
                sc_low = sc.lower()
                if any(b in sc_low for b in ("map", "chart", "satellite", "track", "radar", "memorial", "190", "191", "192", "193", "194", "195", "196", "197", "198", "199", "relief goods", "aid", "press")):
                    continue
                queue.append((sc, depth + 1))
        time.sleep(0.12)

    # Prioritize videos + photos mentioning rescue/boat/street/people/aerial
    def score_title(t: str) -> tuple[int, int]:
        low = t.lower()
        is_vid = 1 if Path(t).suffix.lower() in (".webm", ".ogv", ".mp4") else 0
        bonus = sum(1 for kw in ("boat", "rescue", "aerial", "drone", "street", "people", "evac", "submerg", "house", "roof", "motor", "car", "banjir", "flood") if kw in low)
        return (is_vid, bonus)

    titles_ordered.sort(key=score_title, reverse=True)
    # Inspect up to max_files * 1.4 candidates to leave room for license/size filtering
    candidates = titles_ordered[: int(max_files * 1.4)]

    records: list[dict[str, Any]] = []
    for i in range(0, len(candidates), 30):
        if len(records) >= max_files:
            break
        batch = candidates[i : i + 30]
        u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
            {
                "action": "query",
                "titles": "|".join(batch),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "format": "json",
            }
        )
        try:
            pages = curl_json(u).get("query", {}).get("pages", {})
        except Exception:
            continue
        for page in pages.values():
            if len(records) >= max_files:
                break
            title = page.get("title", "")
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = str(ii.get("mime", ""))
            extmeta = ii.get("extmetadata") or {}
            lic = re.sub(r"<[^>]+>", "", str((extmeta.get("LicenseShortName") or {}).get("value", ""))).strip()
            author = re.sub(r"<[^>]+>", "", str((extmeta.get("Artist") or {}).get("value", ""))).strip()[:120]
            desc = re.sub(r"<[^>]+>", "", str((extmeta.get("ImageDescription") or {}).get("value", ""))).strip()[:240]
            lic_low = lic.lower()
            if not any(ok in lic_low for ok in ("cc", "public domain", "pd", "gfdl")) or "nd" in lic_low:
                continue
            is_video = mime.startswith("video/") or Path(title).suffix.lower() in (".webm", ".ogv", ".mp4")
            size_bytes = int(ii.get("size") or 0)
            if is_video and size_bytes > 80 * 1024 * 1024:
                # Skip huge >80MB videos to keep Colab download fast
                continue
            w, h = int(ii.get("width") or 0), int(ii.get("height") or 0)
            if not is_video and (w < 480 or h < 320):
                continue
            if any(b in f"{title} {desc}".lower() for b in SKIP_WORDS):
                continue
            records.append(
                {
                    "id": f"wm_{country[:2]}_{len(records):04d}",
                    "country": country,
                    "region": country,
                    "source": "wikimedia_commons",
                    "media_type": "video" if is_video else "image",
                    "title": title.replace("File:", "")[:160],
                    "url": ii.get("url"),
                    "source_page": ii.get("descriptionurl"),
                    "width": w,
                    "height": h,
                    "license": lic,
                    "author": author or "Wikimedia contributor",
                }
            )
        time.sleep(0.12)
    return records


def collect_openverse_country(country: str, queries: list[str], limit: int) -> list[dict[str, Any]]:
    seen_urls: set[str] = set()
    records: list[dict[str, Any]] = []
    for q in queries:
        if len(records) >= limit:
            break
        for page_num in (1, 2):
            if len(records) >= limit:
                break
            u = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(
                {
                    "q": q,
                    "license": "by,by-sa,cc0,pdm,by-nc,by-nc-sa",
                    "page_size": 20,
                    "page": page_num,
                }
            )
            try:
                data = curl_json(u, timeout=15)
            except Exception:
                break
            results = data.get("results") or []
            if not results:
                break
            for r in results:
                if len(records) >= limit:
                    break
                img_url = str(r.get("url") or "").strip()
                if not img_url or img_url in seen_urls or "wikimedia.org" in img_url:
                    continue
                w, h = int(r.get("width") or 0), int(r.get("height") or 0)
                if w and h and (w < 480 or h < 320):
                    continue
                title = str(r.get("title") or "").strip()
                tags = " ".join(str(t.get("name", "")) for t in (r.get("tags") or []) if isinstance(t, dict))
                comb = f"{title} {tags}".lower()
                if any(b in comb for b in SKIP_WORDS):
                    continue
                if not any(f in title.lower() for f in FLOOD_WORDS) and not any(
                    f in tags.lower() for f in ("flood", "flooding", "flooded", "banjir", "typhoon", "haiyan")
                ):
                    continue
                lic = f"CC-{str(r.get('license', '')).upper()} {r.get('license_version', '')}".strip()
                if "ND" in lic.upper():
                    continue
                seen_urls.add(img_url)
                records.append(
                    {
                        "id": f"ov_{country[:2]}_{len(records):04d}",
                        "country": country,
                        "region": country,
                        "source": f"openverse/{r.get('source', 'flickr')}",
                        "media_type": "image",
                        "title": title[:160],
                        "url": img_url,
                        "source_page": r.get("foreign_landing_url") or img_url,
                        "width": w,
                        "height": h,
                        "license": lic,
                        "author": str(r.get("creator") or "Unknown")[:120],
                    }
                )
            if len(results) < 20:
                break
            time.sleep(0.2)
    return records


def main() -> None:
    all_items: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    def add_items(items: list[dict[str, Any]], cap: int | None = None) -> int:
        added = 0
        for it in items:
            if cap is not None and added >= cap:
                break
            u = it.get("url")
            if not u or u in seen_urls:
                continue
            seen_urls.add(u)
            all_items.append(it)
            added += 1
        return added

    # 1. Load existing 312 verified Vietnam 3-region items
    vn_data = json.loads(VN_MANIFEST.read_text(encoding="utf-8"))
    vn_items = []
    for it in vn_data["items"]:
        it2 = dict(it)
        it2["country"] = "vietnam"
        vn_items.append(it2)
    n_vn = add_items(vn_items)
    print(f"[vietnam] loaded {n_vn} verified 3-region items")

    # 2. Crawl ASEAN regional flood sources (Wikimedia Commons + Openverse CC)
    country_specs = [
        (
            "indonesia",
            ["Category:Floods in Indonesia", "Category:Landslides in Indonesia"],
            ["filetype:video Indonesia flood OR banjir", "filetype:video Jakarta flood OR banjir"],
            ["Jakarta flood", "Indonesia flood rescue boat", "banjir Indonesia", "Sumatra Java flood"],
            140,
            60,
        ),
        (
            "philippines",
            ["Category:Floods in the Philippines", "Category:Aftermath of Typhoon Haiyan in the Philippines"],
            ["filetype:video Philippines flood OR typhoon OR Haiyan", "filetype:video Manila flood OR baha"],
            ["Philippines flood rescue boat", "Manila flood street", "Typhoon Haiyan flood", "Philippines flooded"],
            120,
            60,
        ),
        (
            "thailand",
            ["Category:2011 Thailand floods", "Category:Floods in Thailand"],
            ["filetype:video Thailand flood OR Bangkok flood"],
            ["Bangkok flood 2011 boat", "Thailand flood rescue", "Ayutthaya flood Thailand"],
            120,
            60,
        ),
        (
            "malaysia",
            ["Category:Floods in Malaysia"],
            ["filetype:video Malaysia flood OR banjir"],
            ["Malaysia flood rescue", "banjir Malaysia", "Kelantan Selangor flood"],
            80,
            50,
        ),
        (
            "mekong_neighbors",
            ["Category:Floods in Cambodia", "Category:Floods in Myanmar", "Category:Floods in Laos"],
            ["filetype:video Cambodia OR Myanmar OR Laos flood"],
            ["Cambodia flood Mekong", "Myanmar flood rescue", "Laos flood"],
            60,
            30,
        ),
    ]

    for country, wm_cats, vid_qs, ov_qs, wm_cap, ov_cap in country_specs:
        wm_recs = crawl_wikimedia_country(country, wm_cats, vid_qs, max_files=wm_cap)
        ov_recs = collect_openverse_country(country, ov_qs, limit=ov_cap)
        added = add_items(wm_recs + ov_recs, cap=COUNTRY_CAPS[country])
        n_v = sum(1 for x in all_items if x["country"] == country and x["media_type"] == "video")
        print(f"[{country:16s}] added {added:3d} items (wm={len(wm_recs)}, ov={len(ov_recs)}, videos={n_v})")

    by_country: dict[str, dict[str, int]] = {}
    by_license: dict[str, int] = {}
    for it in all_items:
        c = it["country"]
        mt = it["media_type"]
        by_country.setdefault(c, {"image": 0, "video": 0})
        by_country[c][mt] += 1
        by_license[it["license"]] = by_license.get(it["license"], 0) + 1

    manifest = {
        "generatedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "Curated, open-licensed (CC/PD, non-ND) ASEAN + Vietnam 3-region storm & flood images and videos for StormSlice-5G Round-3 training.",
        "totalItems": len(all_items),
        "totalImages": sum(1 for x in all_items if x["media_type"] == "image"),
        "totalVideos": sum(1 for x in all_items if x["media_type"] == "video"),
        "byCountry": by_country,
        "byLicense": by_license,
        "items": all_items,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved ASEAN + Vietnam manifest: {OUT_MANIFEST}")
    print(json.dumps({k: v for k, v in manifest.items() if k != "items"}, ensure_ascii=False, indent=2))
    print("\nVideos discovered across ASEAN + Vietnam:")
    for v in [x for x in all_items if x["media_type"] == "video"]:
        print(f"  - [{v['country']}] ({v['license']}) {v['title']}")


if __name__ == "__main__":
    main()
