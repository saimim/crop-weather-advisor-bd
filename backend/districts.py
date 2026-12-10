"""Reference data: the 64 districts of Bangladesh and the crops the advisor covers.

Coordinates are approximate district headquarters (used to query weather and draw map points).
"""

from __future__ import annotations

import difflib
import re
import unicodedata

# (name, name_bn, division, lat, lon)
_DISTRICT_ROWS = [
    # Dhaka division
    ("Dhaka", "ঢাকা", "Dhaka", 23.81, 90.41),
    ("Gazipur", "গাজীপুর", "Dhaka", 24.00, 90.42),
    ("Narayanganj", "নারায়ণগঞ্জ", "Dhaka", 23.62, 90.50),
    ("Narsingdi", "নরসিংদী", "Dhaka", 23.92, 90.72),
    ("Manikganj", "মানিকগঞ্জ", "Dhaka", 23.86, 90.00),
    ("Munshiganj", "মুন্সিগঞ্জ", "Dhaka", 23.54, 90.53),
    ("Tangail", "টাঙ্গাইল", "Dhaka", 24.25, 89.92),
    ("Kishoreganj", "কিশোরগঞ্জ", "Dhaka", 24.44, 90.78),
    ("Faridpur", "ফরিদপুর", "Dhaka", 23.61, 89.84),
    ("Rajbari", "রাজবাড়ী", "Dhaka", 23.76, 89.64),
    ("Gopalganj", "গোপালগঞ্জ", "Dhaka", 23.01, 89.83),
    ("Madaripur", "মাদারীপুর", "Dhaka", 23.16, 90.19),
    ("Shariatpur", "শরীয়তপুর", "Dhaka", 23.24, 90.43),
    # Chattogram division
    ("Chattogram", "চট্টগ্রাম", "Chattogram", 22.36, 91.78),
    ("Cox's Bazar", "কক্সবাজার", "Chattogram", 21.43, 92.01),
    ("Cumilla", "কুমিল্লা", "Chattogram", 23.46, 91.18),
    ("Brahmanbaria", "ব্রাহ্মণবাড়িয়া", "Chattogram", 23.96, 91.11),
    ("Chandpur", "চাঁদপুর", "Chattogram", 23.23, 90.67),
    ("Feni", "ফেনী", "Chattogram", 23.02, 91.40),
    ("Noakhali", "নোয়াখালী", "Chattogram", 22.87, 91.10),
    ("Lakshmipur", "লক্ষ্মীপুর", "Chattogram", 22.94, 90.83),
    ("Khagrachhari", "খাগড়াছড়ি", "Chattogram", 23.12, 91.98),
    ("Rangamati", "রাঙ্গামাটি", "Chattogram", 22.65, 92.18),
    ("Bandarban", "বান্দরবান", "Chattogram", 22.20, 92.22),
    # Rajshahi division
    ("Rajshahi", "রাজশাহী", "Rajshahi", 24.37, 88.60),
    ("Natore", "নাটোর", "Rajshahi", 24.42, 89.00),
    ("Naogaon", "নওগাঁ", "Rajshahi", 24.80, 88.94),
    ("Chapai Nawabganj", "চাঁপাইনবাবগঞ্জ", "Rajshahi", 24.60, 88.27),
    ("Pabna", "পাবনা", "Rajshahi", 24.01, 89.23),
    ("Sirajganj", "সিরাজগঞ্জ", "Rajshahi", 24.45, 89.70),
    ("Bogura", "বগুড়া", "Rajshahi", 24.85, 89.37),
    ("Joypurhat", "জয়পুরহাট", "Rajshahi", 25.10, 89.02),
    # Khulna division
    ("Khulna", "খুলনা", "Khulna", 22.82, 89.55),
    ("Bagerhat", "বাগেরহাট", "Khulna", 22.65, 89.79),
    ("Satkhira", "সাতক্ষীরা", "Khulna", 22.72, 89.07),
    ("Jashore", "যশোর", "Khulna", 23.17, 89.21),
    ("Narail", "নড়াইল", "Khulna", 23.17, 89.50),
    ("Magura", "মাগুরা", "Khulna", 23.49, 89.42),
    ("Jhenaidah", "ঝিনাইদহ", "Khulna", 23.54, 89.17),
    ("Kushtia", "কুষ্টিয়া", "Khulna", 23.90, 89.12),
    ("Chuadanga", "চুয়াডাঙ্গা", "Khulna", 23.64, 88.84),
    ("Meherpur", "মেহেরপুর", "Khulna", 23.76, 88.63),
    # Barishal division
    ("Barishal", "বরিশাল", "Barishal", 22.70, 90.37),
    ("Bhola", "ভোলা", "Barishal", 22.69, 90.65),
    ("Patuakhali", "পটুয়াখালী", "Barishal", 22.36, 90.33),
    ("Barguna", "বরগুনা", "Barishal", 22.15, 90.11),
    ("Pirojpur", "পিরোজপুর", "Barishal", 22.58, 89.97),
    ("Jhalokati", "ঝালকাঠি", "Barishal", 22.64, 90.20),
    # Sylhet division
    ("Sylhet", "সিলেট", "Sylhet", 24.89, 91.87),
    ("Moulvibazar", "মৌলভীবাজার", "Sylhet", 24.48, 91.77),
    ("Habiganj", "হবিগঞ্জ", "Sylhet", 24.37, 91.42),
    ("Sunamganj", "সুনামগঞ্জ", "Sylhet", 25.07, 91.40),
    # Rangpur division
    ("Rangpur", "রংপুর", "Rangpur", 25.75, 89.25),
    ("Dinajpur", "দিনাজপুর", "Rangpur", 25.63, 88.64),
    ("Thakurgaon", "ঠাকুরগাঁও", "Rangpur", 26.03, 88.46),
    ("Panchagarh", "পঞ্চগড়", "Rangpur", 26.34, 88.55),
    ("Nilphamari", "নীলফামারী", "Rangpur", 25.93, 88.86),
    ("Lalmonirhat", "লালমনিরহাট", "Rangpur", 25.92, 89.45),
    ("Kurigram", "কুড়িগ্রাম", "Rangpur", 25.81, 89.64),
    ("Gaibandha", "গাইবান্ধা", "Rangpur", 25.33, 89.53),
    # Mymensingh division
    ("Mymensingh", "ময়মনসিংহ", "Mymensingh", 24.75, 90.41),
    ("Jamalpur", "জামালপুর", "Mymensingh", 24.92, 89.95),
    ("Sherpur", "শেরপুর", "Mymensingh", 25.02, 90.02),
    ("Netrokona", "নেত্রকোণা", "Mymensingh", 24.88, 90.73),
]

DIVISIONS_BN = {
    "Dhaka": "ঢাকা",
    "Chattogram": "চট্টগ্রাম",
    "Rajshahi": "রাজশাহী",
    "Khulna": "খুলনা",
    "Barishal": "বরিশাল",
    "Sylhet": "সিলেট",
    "Rangpur": "রংপুর",
    "Mymensingh": "ময়মনসিংহ",
}
DIVISIONS = list(DIVISIONS_BN)

DISTRICTS: list[dict] = [
    {
        "name": n,
        "name_bn": bn,
        "division": div,
        "division_bn": DIVISIONS_BN[div],
        "lat": lat,
        "lon": lon,
    }
    for n, bn, div, lat, lon in _DISTRICT_ROWS
]
DISTRICT_NAMES = [d["name"] for d in DISTRICTS]
DISTRICT_BY_NAME = {d["name"]: d for d in DISTRICTS}

# Older / alternative English spellings seen in BBS tables and GeoJSON files
DISTRICT_ALIASES = {
    "chittagong": "Chattogram",
    "comilla": "Cumilla",
    "bogra": "Bogura",
    "jessore": "Jashore",
    "barisal": "Barishal",
    "nawabganj": "Chapai Nawabganj",
    "chapainawabganj": "Chapai Nawabganj",
    "chapai nababganj": "Chapai Nawabganj",
    "maulvibazar": "Moulvibazar",
    "moulvi bazar": "Moulvibazar",
    "jhalakati": "Jhalokati",
    "jhalokathi": "Jhalokati",
    "jhalakathi": "Jhalokati",
    "netrakona": "Netrokona",
    "khagrachari": "Khagrachhari",
    "coxs bazar": "Cox's Bazar",
    "cox's bazar": "Cox's Bazar",
    "coxsbazar": "Cox's Bazar",
    "brahamanbaria": "Brahmanbaria",
    "lakshmipur": "Lakshmipur",
    "laxmipur": "Lakshmipur",
    "narshingdi": "Narsingdi",
    "kishorganj": "Kishoreganj",
    "munshigonj": "Munshiganj",
    "shariatpur": "Shariatpur",
    "sariatpur": "Shariatpur",
    "rangamati": "Rangamati",
    "rangamati hill district": "Rangamati",
    "parbattya chattagram": "Rangamati",
    "panchagar": "Panchagarh",
    "thakurgoan": "Thakurgaon",
    "gaibanda": "Gaibandha",
    "sirajgonj": "Sirajganj",
    "netrokona": "Netrokona",
    "jaipurhat": "Joypurhat",
    "joypurhat": "Joypurhat",
    "kustia": "Kushtia",
    "jhenaidaha": "Jhenaidah",
    "jhenidah": "Jhenaidah",
    "potuakhali": "Patuakhali",
    "hobiganj": "Habiganj",
    "sunamgonj": "Sunamganj",
    "dacca": "Dhaka",
}

# ---------------------------------------------------------------------------
# Crops
# ---------------------------------------------------------------------------
CROPS: dict[str, dict] = {
    "boro": {"name": "Boro rice", "name_bn": "বোরো ধান", "group": "rice", "price_label": "Coarse rice"},
    "aman": {"name": "Aman rice", "name_bn": "আমন ধান", "group": "rice", "price_label": "Coarse rice"},
    "aus": {"name": "Aus rice", "name_bn": "আউশ ধান", "group": "rice", "price_label": "Coarse rice"},
    "wheat": {"name": "Wheat", "name_bn": "গম", "group": "cereal", "price_label": "Wheat"},
    "potato": {"name": "Potato", "name_bn": "আলু", "group": "tuber", "price_label": "Potato"},
    "jute": {"name": "Jute", "name_bn": "পাট", "group": "fibre", "price_label": "Jute (fibre)"},
    "maize": {"name": "Maize", "name_bn": "ভুট্টা", "group": "cereal", "price_label": "Maize"},
    "mustard": {"name": "Mustard", "name_bn": "সরিষা", "group": "oilseed", "price_label": "Mustard seed"},
}
CROP_KEYS = list(CROPS)

# Words people may use for each crop (English + Bangla), used by the offline router
CROP_KEYWORDS = {
    "boro": ["boro", "বোরো"],
    "aman": ["aman", "amon", "আমন"],
    "aus": ["aus", "আউশ"],
    "wheat": ["wheat", "গম"],
    "potato": ["potato", "আলু"],
    "jute": ["jute", "পাট"],
    "maize": ["maize", "corn", "ভুট্টা"],
    "mustard": ["mustard", "সরিষা", "সর্ষে"],
}


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).strip().lower()
    text = text.replace("’", "'")
    text = re.sub(r"\b(district|zila|zilla)\b", "", text)
    text = text.replace("জেলা", "")
    return re.sub(r"\s+", " ", text).strip()


_LOOKUP: dict[str, str] = {}
for _d in DISTRICTS:
    _LOOKUP[_norm(_d["name"])] = _d["name"]
    _LOOKUP[_norm(_d["name"]).replace(" ", "")] = _d["name"]
    _LOOKUP[_norm(_d["name_bn"])] = _d["name"]
for _alias, _target in DISTRICT_ALIASES.items():
    _LOOKUP[_norm(_alias)] = _target


def resolve_district(text: str | None, cutoff: float = 0.78) -> str | None:
    """Map any spelling (English, Bangla, old spelling, small typo) to the canonical district name."""
    if not text:
        return None
    key = _norm(text)
    if key in _LOOKUP:
        return _LOOKUP[key]
    if key.replace(" ", "") in _LOOKUP:
        return _LOOKUP[key.replace(" ", "")]
    match = difflib.get_close_matches(key, list(_LOOKUP), n=1, cutoff=cutoff)
    return _LOOKUP[match[0]] if match else None


def find_districts_in_text(text: str) -> list[str]:
    """Return canonical district names mentioned anywhere in free text (English or Bangla)."""
    norm = _norm(text)
    found: list[str] = []
    # longest names first so "Chapai Nawabganj" wins over partial matches
    for key in sorted(_LOOKUP, key=len, reverse=True):
        if len(key) < 3:
            continue
        is_ascii = key.isascii()
        pattern = rf"(?<![a-z]){re.escape(key)}(?![a-z])" if is_ascii else re.escape(key)
        if re.search(pattern, norm):
            name = _LOOKUP[key]
            if name not in found:
                found.append(name)
    return found


def resolve_crop(text: str | None) -> str | None:
    if not text:
        return None
    key = _norm(text)
    if key in CROPS:
        return key
    for crop, words in CROP_KEYWORDS.items():
        if any(w in key for w in words):
            return crop
    for crop, meta in CROPS.items():
        if key in (_norm(meta["name"]), _norm(meta["name_bn"])):
            return crop
    if "rice" in key or "ধান" in key or "paddy" in key:
        return None  # ambiguous: caller decides the season
    return None


def find_crops_in_text(text: str) -> list[str]:
    norm = _norm(text)
    found = []
    for crop, words in CROP_KEYWORDS.items():
        for w in words:
            pattern = rf"(?<![a-z]){re.escape(w)}(?![a-z])" if w.isascii() else re.escape(w)
            if re.search(pattern, norm):
                found.append(crop)
                break
    return found


def district_label(name: str, lang: str = "en") -> str:
    d = DISTRICT_BY_NAME.get(name)
    if not d:
        return name
    return d["name_bn"] if lang == "bn" else d["name"]


def crop_label(crop: str, lang: str = "en") -> str:
    meta = CROPS.get(crop)
    if not meta:
        return crop
    return meta["name_bn"] if lang == "bn" else meta["name"]


def division_label(division: str, lang: str = "en") -> str:
    return DIVISIONS_BN.get(division, division) if lang == "bn" else division


BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def bn_num(value, lang: str = "bn") -> str:
    """Render a number with Bangla digits when lang == 'bn'."""
    s = str(value)
    return s.translate(BN_DIGITS) if lang == "bn" else s


assert len(DISTRICTS) == 64, "Bangladesh has 64 districts"
