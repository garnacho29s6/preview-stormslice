"""Collect & license-audit open Vietnam 3-region storm/flood images & videos for StormSlice-5G.

Sources (100% open APIs, zero scraping of copyrighted news, zero login/API keys):
1. Wikimedia Commons MediaWiki API (CC0 / CC-BY / CC-BY-SA images & .webm flood videos)
2. Openverse official Creative Commons API (Flickr CC & Wikimedia images, excluding ND licenses)

Output:
    training/vietnam_3regions_flood_manifest.json
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any

OUT_MANIFEST = Path(__file__).resolve().parent / "vietnam_3regions_flood_manifest.json"
USER_AGENT = "StormSlice5G-Research/2.2 (https://github.com/ronaldobp223/stormslice-5g)"

SKIP_WORDS = (
    "map", "chart", "diagram", "logo", "emblem", "flag", "coat of arms", "svg",
    "satellite", "track", "radar", "report", "poster", "museum", "statue",
    "1915", "1964", "1965", "1974", "sand dune", "dunes", "mui ne", "bubalo",
    "water buffalo", "newspaper", "manual", "ecdm", "copernicus", "cira",
    "banner", "icon", "stamp", "coin", "cartoon", "drawing", "painting",
    "climate change", "road to dalat",
)

FLOOD_WORDS = (
    "flood", "inundat", "typhoon", "storm", "landslide", "submerg", "deluge",
    "lũ", "lụt", "ngập", "bão", "sạt lở", "triều cường", "nước nổi",
    "yagi", "ketsana", "haiyan", "damrey", "noru", "molave", "nari", "mirinae",
    "inundita", "elbordi", "akvokirlo", "vadado", "heavy rain", "downpour",
)

REGION_KEYWORDS = {
    "mien_bac": (
        "hanoi", "hà nội", "ha noi", "lao cai", "lào cai", "yen bai", "yên bái",
        "thai nguyen", "thái nguyên", "hai phong", "hải phòng", "quang ninh", "quảng ninh",
        "bac giang", "bắc giang", "cao ngan", "cau river", "sông cầu", "red river", "sông hồng",
        "son la", "sơn la", "tuyen quang", "tuyên quang", "phu tho", "phú thọ", "lang son",
        "nam dinh", "ninh binh", "vinh phuc", "northern vietnam", "miền bắc", "yagi",
    ),
    "mien_trung": (
        "hue", "huế", "hoi an", "hội an", "da nang", "đà nẵng", "danang",
        "quang ngai", "quảng ngãi", "quang nam", "quảng nam", "quang binh", "quảng bình",
        "quang tri", "quảng trị", "ha tinh", "hà tĩnh", "nghe an", "nghệ an",
        "thanh hoa", "thanh hóa", "binh dinh", "bình định", "quy nhon", "quy nhơn",
        "phu yen", "phú yên", "nha trang", "khanh hoa", "khánh hòa", "central vietnam",
        "miền trung", "ketsana", "haiyan", "dak lak", "gia lai", "kon tum", "thua thien",
    ),
    "mien_nam": (
        "ho chi minh", "hồ chí minh", "saigon", "sài gòn", "hcmc", "can tho", "cần thơ",
        "mekong", "cửu long", "cuu long", "bassac", "sông hậu", "an giang", "dong thap",
        "đồng tháp", "ben tre", "bến tre", "vinh long", "vĩnh long", "ca mau", "cà mau",
        "kien giang", "kiên giang", "tien giang", "tiền giang", "long an", "o long vi",
        "ô long vĩ", "southern vietnam", "miền nam", "chau doc", "châu đốc", "my tho",
        "dong nai", "binh duong", "vung tau", "phu quoc",
    ),
}

VN_ANCHORS = (
    "vietnam", "việt nam", "viet nam",
    *REGION_KEYWORDS["mien_bac"],
    *REGION_KEYWORDS["mien_trung"],
    *REGION_KEYWORDS["mien_nam"],
)


def curl_json(url: str, timeout: int = 18) -> dict[str, Any]:
    out = subprocess.check_output(
        ["curl.exe", "-sL", "--max-time", str(timeout), "-A", USER_AGENT, url],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return json.loads(out)


def classify_region(text: str, default_region: str = "vietnam_general") -> str:
    low = text.lower()
    scores = {r: sum(1 for kw in kws if kw in low) for r, kws in REGION_KEYWORDS.items()}
    best_r = max(scores, key=lambda r: scores[r])
    return best_r if scores[best_r] > 0 else default_region


def is_clean_flood_media(text: str, *, require_vn: bool = True, require_flood: bool = True) -> bool:
    low = text.lower()
    if any(bad in low for bad in SKIP_WORDS):
        return False
    if require_vn and not any(v in low for v in VN_ANCHORS):
        return False
    if require_flood and not any(f in low for f in FLOOD_WORDS):
        return False
    return True


def collect_wikimedia() -> list[dict[str, Any]]:
    categories = [
        ("Category:2008 Hanoi floods", "mien_bac"),
        ("Category:2024 floods in Vietnam", "mien_bac"),
        ("Category:2020 floods in Vietnam", "mien_trung"),
        ("Category:2013 floods in Vietnam", "mien_trung"),
        ("Category:Aftermath of Typhoon Haiyan in Quang Ngai", "mien_trung"),
        ("Category:Videos of aftermath of Typhoon Haiyan in Quang Ngai", "mien_trung"),
        ("Category:Videos of floods in Vietnam", "mien_trung"),
        ("Category:Floods in Vietnam", "vietnam_general"),
        ("Category:Landslides in Vietnam", "vietnam_general"),
        ("Category:Typhoons in Vietnam", "vietnam_general"),
    ]
    title_to_hint: dict[str, str] = {}
    for cat, default_reg in categories:
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "categorymembers", "cmtitle": cat, "cmlimit": 200, "format": "json"}
        )
        try:
            cms = curl_json(url).get("query", {}).get("categorymembers", [])
        except Exception:
            continue
        for item in cms:
            if item.get("ns") != 6:
                continue
            title = item["title"]
            ext = Path(title).suffix.lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webm", ".ogv", ".mp4"):
                continue
            if any(bad in title.lower() for bad in SKIP_WORDS):
                continue
            title_to_hint.setdefault(title, default_reg)

    # Also run targeted Wikimedia file + video searches for Typhoon Yagi & 3-region floods
    extra_searches = [
        ("Typhoon Yagi Hanoi OR Hai Phong OR Quang Ninh OR Lao Cai OR Yen Bai OR Thai Nguyen", "mien_bac"),
        ("flood Hoi An OR Hue OR Da Nang", "mien_trung"),
        ("flood Saigon OR Ho Chi Minh OR Can Tho OR Mekong Vietnam", "mien_nam"),
        ("filetype:video Vietnam flood OR typhoon OR storm", "vietnam_general"),
        ("filetype:video Hanoi OR Saigon OR Ho Chi Minh OR Hue OR Hoi An OR Mekong flood OR storm OR rain", "vietnam_general"),
    ]
    for q, default_reg in extra_searches:
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": q, "srnamespace": 6, "srlimit": 40, "format": "json"}
        )
        try:
            hits = curl_json(url).get("query", {}).get("search", [])
        except Exception:
            continue
        for h in hits:
            title = h["title"]
            ext = Path(title).suffix.lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webm", ".ogv", ".mp4"):
                continue
            if is_clean_flood_media(title, require_vn=True, require_flood=True):
                title_to_hint.setdefault(title, default_reg)

    # Fetch direct URLs, dimensions, and exact Creative Commons license metadata in batches of 30
    titles = sorted(title_to_hint.keys())
    records: list[dict[str, Any]] = []
    for i in range(0, len(titles), 30):
        batch = titles[i : i + 30]
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
            {
                "action": "query",
                "titles": "|".join(batch),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "format": "json",
            }
        )
        try:
            pages = curl_json(url).get("query", {}).get("pages", {})
        except Exception:
            continue
        for page in pages.values():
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
            w, h = int(ii.get("width") or 0), int(ii.get("height") or 0)
            if not is_video and (w < 480 or h < 320):
                continue
            combined_text = f"{title} {desc}"
            if any(bad in combined_text.lower() for bad in SKIP_WORDS):
                continue
            region = classify_region(combined_text, default_region=title_to_hint.get(title, "vietnam_general"))
            records.append(
                {
                    "id": f"wm_{len(records):04d}",
                    "source": "wikimedia_commons",
                    "media_type": "video" if is_video else "image",
                    "region": region,
                    "title": title.replace("File:", ""),
                    "url": ii.get("url"),
                    "source_page": ii.get("descriptionurl"),
                    "width": w,
                    "height": h,
                    "license": lic,
                    "author": author or "Wikimedia contributor",
                }
            )
    return records


def collect_openverse() -> list[dict[str, Any]]:
    queries = [
        # Miền Bắc
        ("Hanoi flood", "mien_bac"),
        ("Hanoi flooded street", "mien_bac"),
        ("Typhoon Yagi Vietnam", "mien_bac"),
        ("flood Northern Vietnam", "mien_bac"),
        ("Hai Phong storm flood", "mien_bac"),
        ("Yen Bai Lao Cai Thai Nguyen flood", "mien_bac"),
        # Miền Trung
        ("Hoi An flood", "mien_trung"),
        ("Hoi An flooded boat", "mien_trung"),
        ("Hue flood Vietnam", "mien_trung"),
        ("Da Nang flood", "mien_trung"),
        ("Central Vietnam flood", "mien_trung"),
        ("Quang Binh Quang Ngai flood", "mien_trung"),
        # Miền Nam
        ("Ho Chi Minh City flood", "mien_nam"),
        ("Saigon flooded street", "mien_nam"),
        ("Mekong Delta flood Vietnam", "mien_nam"),
        ("Can Tho flood", "mien_nam"),
        ("An Giang Dong Thap flood", "mien_nam"),
        # Toàn quốc
        ("Vietnam flood boat", "vietnam_general"),
        ("Vietnam typhoon flood", "vietnam_general"),
        ("Vietnam flooded", "vietnam_general"),
    ]
    seen_urls: set[str] = set()
    records: list[dict[str, Any]] = []

    for q, hint_reg in queries:
        for page_num in (1, 2, 3):
            url = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(
                {
                    "q": q,
                    "license": "by,by-sa,cc0,pdm,by-nc,by-nc-sa",
                    "page_size": 20,
                    "page": page_num,
                }
            )
            try:
                data = curl_json(url, timeout=15)
            except Exception:
                break
            results = data.get("results") or []
            if not results:
                break
            for r in results:
                img_url = str(r.get("url") or "").strip()
                if not img_url or img_url in seen_urls:
                    continue
                if "wikimedia.org" in img_url:
                    # Prefer Wikimedia direct collection to avoid duplicates
                    continue
                w, h = int(r.get("width") or 0), int(r.get("height") or 0)
                if w and h and (w < 480 or h < 320):
                    continue
                title = str(r.get("title") or "").strip()
                tags = " ".join(str(t.get("name", "")) for t in (r.get("tags") or []) if isinstance(t, dict))
                combined = f"{title} {tags}"
                # Require flood/storm keyword in title OR strong flood tag (avoids unrelated tourist photos)
                if not is_clean_flood_media(combined, require_vn=True, require_flood=True):
                    continue
                if not any(f in title.lower() for f in FLOOD_WORDS) and not any(
                    f in tags.lower() for f in ("flood", "flooding", "flooded", "typhoon", "inundation", "yagi", "storm")
                ):
                    continue
                lic = f"CC-{str(r.get('license', '')).upper()} {r.get('license_version', '')}".strip()
                if "ND" in lic.upper():
                    continue
                seen_urls.add(img_url)
                region = classify_region(combined, default_region=hint_reg)
                records.append(
                    {
                        "id": f"ov_{len(records):04d}",
                        "source": f"openverse/{r.get('source', 'flickr')}",
                        "media_type": "image",
                        "region": region,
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
            time.sleep(0.25)
    return records


def main() -> None:
    wm = collect_wikimedia()
    ov = collect_openverse()

    # Deduplicate across both sources by normalized URL
    all_items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in wm + ov:
        u = item.get("url")
        if not u or u in seen:
            continue
        seen.add(u)
        all_items.append(item)

    by_region: dict[str, dict[str, int]] = {}
    by_license: dict[str, int] = {}
    for it in all_items:
        r = it["region"]
        mt = it["media_type"]
        by_region.setdefault(r, {"image": 0, "video": 0})
        by_region[r][mt] += 1
        by_license[it["license"]] = by_license.get(it["license"], 0) + 1

    manifest = {
        "generatedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "Curated, open-licensed (CC/PD, non-ND) Vietnam 3-region storm & flood images and videos for StormSlice-5G Round-2 training.",
        "totalItems": len(all_items),
        "totalImages": sum(1 for x in all_items if x["media_type"] == "image"),
        "totalVideos": sum(1 for x in all_items if x["media_type"] == "video"),
        "byRegion": by_region,
        "byLicense": by_license,
        "items": all_items,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved manifest: {OUT_MANIFEST}")
    print(json.dumps({k: v for k, v in manifest.items() if k != "items"}, ensure_ascii=False, indent=2))
    print("\nSample items per region:")
    for reg in ("mien_bac", "mien_trung", "mien_nam", "vietnam_general"):
        samples = [x for x in all_items if x["region"] == reg][:5]
        print(f"  [{reg}] ({len([x for x in all_items if x['region']==reg])}):")
        for s in samples:
            print(f"    - ({s['media_type']}, {s['license']}) {s['title'][:85]}")


if __name__ == "__main__":
    main()
