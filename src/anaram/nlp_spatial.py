from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from anaram.analytics import AFGHAN_PROVINCES_CORE as AFGHAN_PROVINCES
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    analysis_dir,
    build_df_coverage_stats,
    load_dedup_articles_df,
    write_analysis_meta,
)
from anaram.normalize import normalize_dari

logger = logging.getLogger(__name__)

# Province centroids for spatial mapping (all 34 provinces of Afghanistan)
PROVINCE_COORDS: Dict[str, Tuple[float, float]] = {
    "Kabul": (34.5553, 69.2075), "Herat": (34.3529, 62.2040), "Kandahar": (31.6289, 65.7372),
    "Balkh": (36.7090, 67.1109), "Nangarhar": (34.4302, 70.4515), "Helmand": (31.5938, 64.3716),
    "Ghazni": (33.5451, 68.4174), "Kunduz": (36.7286, 68.8681), "Badakhshan": (37.1166, 70.5800),
    "Baghlan": (35.9446, 68.7151), "Bamyan": (34.8100, 67.8212), "Farah": (32.3745, 62.1164),
    "Faryab": (35.9214, 64.7836), "Takhar": (36.7361, 69.5345), "Paktia": (33.5974, 69.2259),
    "Khost": (33.3395, 69.9204), "Parwan": (35.0136, 69.1714), "Logar": (34.0146, 69.0189),
    "Ghor": (34.5225, 65.2517), "Panjshir": (35.3137, 69.5126), "Daykundi": (33.7218, 66.1306),
    "Jawzjan": (36.6676, 65.7529), "Paktika": (32.9999, 68.7811), "Wardak": (34.3967, 68.8662),
    "Kunar": (34.8731, 71.1469), "Laghman": (34.6714, 70.2094), "Badghis": (34.9874, 63.1289),
    "Nimroz": (30.9596, 61.8604), "Uruzgan": (32.6290, 65.8733), "Zabul": (32.1058, 66.9083),
    "Samangan": (36.2647, 68.0155), "Sar-e Pol": (36.2154, 65.9325), "Kapisa": (35.0229, 69.3316),
    "Nuristan": (35.2219, 70.8229),
}

# Curated District-Level Afghan Gazetteer (115+ strategically & journalistically salient districts across all 34 provinces)
# Format: (district_en, district_fa, province_en, lat, lon, regex_pattern)
AFGHAN_DISTRICTS: List[Tuple[str, str, str, float, float, str]] = [
    # Kabul
    ("Paghman", "پغمان", "Kabul", 34.5879, 68.9509, r"پغمان"),
    ("Bagrami", "بگرامی", "Kabul", 34.4926, 69.2775, r"بگرامی"),
    ("Surobi", "سروبی", "Kabul", 34.5880, 69.7541, r"سروبی"),
    ("Deh Sabz", "ده‌سبز", "Kabul", 34.6512, 69.3228, r"(ده‌سبز|ده\s+سبز)"),
    ("Shakar Dara", "شکردره", "Kabul", 34.6927, 69.1011, r"(شکردره|شکر\s*دره)"),
    ("Qarabagh (Kabul)", "قره‌باغ", "Kabul", 34.8414, 69.1806, r"(قره‌باغ|قره\s+باغ)"),
    ("Dasht-e-Barchi", "دشت برچی", "Kabul", 34.5021, 69.0759, r"(دشت\s+برچی|برچی)"),
    # Herat
    ("Shindand", "شیندند", "Herat", 33.3029, 62.1474, r"شیندند"),
    ("Islam Qala", "اسلام‌قلعه", "Herat", 34.6667, 61.0667, r"(اسلام‌قلعه|اسلام\s+قلعه)"),
    ("Injil", "انجیل", "Herat", 34.3400, 62.2600, r"ولسوالی\s+انجیل"),
    ("Guzara", "گذره", "Herat", 34.2121, 62.2156, r"(گذره|گُذره)"),
    ("Zinda Jan", "زنده‌جان", "Herat", 34.3426, 61.7467, r"(زنده‌جان|زنده\s+جان)"),
    ("Kushk", "کشک رباط سنگی", "Herat", 34.8000, 62.2500, r"(رباط\s+سنگی|کشک\s+کهنه)"),
    ("Chisht-e Sharif", "چشت شریف", "Herat", 34.3469, 63.7361, r"چشت\s+شریف"),
    ("Obe", "اوبه", "Herat", 34.3697, 63.1764, r"ولسوالی\s+اوبه"),
    ("Karukh", "کرخ", "Herat", 34.4811, 62.5863, r"ولسوالی\s+کرخ"),
    ("Pashtun Zarghun", "پشتون زرغون", "Herat", 34.3000, 62.7833, r"پشتون\s+زرغون"),
    # Kandahar
    ("Spin Boldak", "سپین‌بولدک", "Kandahar", 31.0054, 66.3976, r"(سپین‌بولدک|سپین\s+بولدک|اسپین‌بولدک)"),
    ("Panjwayi", "پنجوایی", "Kandahar", 31.5478, 65.4542, r"پنجوایی"),
    ("Zhari", "ژری", "Kandahar", 31.6080, 65.4200, r"ولسوالی\s+ژری"),
    ("Arghandab", "ارغنداب", "Kandahar", 31.6540, 65.6490, r"ارغنداب"),
    ("Maiwand", "میوند", "Kandahar", 31.7333, 65.1333, r"میوند"),
    ("Shah Wali Kot", "شاه‌ولی‌کوت", "Kandahar", 32.0200, 65.8700, r"(شاه‌ولی‌کوت|شاه\s+ولی\s+کوت)"),
    ("Dand", "دند", "Kandahar", 31.5600, 65.7200, r"ولسوالی\s+دند"),
    # Balkh
    ("Hairatan", "حیرتان", "Balkh", 37.2167, 67.4167, r"حیرتان"),
    ("Chimtal", "چمتال", "Balkh", 36.6667, 66.8500, r"چمتال"),
    ("Charbolak", "چهاربولک", "Balkh", 36.7667, 66.7667, r"(چهاربولک|چاربلک)"),
    ("Sholgara", "شولگره", "Balkh", 36.3167, 66.8833, r"شولگره"),
    ("Dawlatabad (Balkh)", "دولت‌آباد", "Balkh", 36.9882, 66.8207, r"(دولت‌آباد|دولت\s+آباد)"),
    ("Dehdadi", "دهدادی", "Balkh", 36.6600, 67.0100, r"دهدادی"),
    ("Kholm", "خلم", "Balkh", 36.6974, 67.6983, r"ولسوالی\s+خلم"),
    # Nangarhar
    ("Torkham", "تورخم", "Nangarhar", 34.1167, 71.0833, r"تورخم"),
    ("Achin", "اچین", "Nangarhar", 34.1180, 70.6950, r"اچین"),
    ("Khogyani", "خوگیانی", "Nangarhar", 34.2500, 70.1800, r"خوگیانی"),
    ("Behsud", "بهسود", "Nangarhar", 34.4500, 70.4800, r"بهسود"),
    ("Chaparhar", "چپرهار", "Nangarhar", 34.3000, 70.3800, r"چپرهار"),
    ("Shinwar", "شینواری", "Nangarhar", 34.2000, 70.8200, r"شینواری"),
    ("Hesarak", "حصارک", "Nangarhar", 34.3300, 69.8500, r"حصارک"),
    # Helmand
    ("Sangin", "سنگین", "Helmand", 32.0728, 64.8359, r"سنگین"),
    ("Marjah", "مارجه", "Helmand", 31.5200, 64.1100, r"مارجه"),
    ("Nad Ali", "نادعلی", "Helmand", 31.6500, 64.2500, r"(نادعلی|ناد\s+علی)"),
    ("Musa Qala", "موسی‌قلعه", "Helmand", 32.4433, 64.7444, r"(موسی‌قلعه|موسی\s+قلعه)"),
    ("Gereshk / Nahri Saraj", "گرشک", "Helmand", 31.8209, 64.5701, r"(گرشک|نهرسراج)"),
    ("Garmsir", "گرمسیر", "Helmand", 31.1000, 64.2000, r"گرمسیر"),
    ("Kajaki", "کجکی", "Helmand", 32.3230, 65.1180, r"کجکی"),
    # Ghazni
    ("Jaghori", "جاغوری", "Ghazni", 33.1244, 67.4590, r"جاغوری"),
    ("Malistan", "مالستان", "Ghazni", 33.2960, 67.1850, r"مالستان"),
    ("Andar", "اندر", "Ghazni", 33.3600, 68.4500, r"ولسوالی\s+اندر"),
    ("Deh Yak", "ده‌یک", "Ghazni", 33.4800, 68.6200, r"(ده‌یک|ده\s+یک)"),
    ("Muqur", "مقر", "Ghazni", 32.8300, 67.7700, r"ولسوالی\s+مقر"),
    ("Giro", "گیرو", "Ghazni", 33.1000, 68.3200, r"ولسوالی\s+گیرو"),
    ("Nawur", "ناور", "Ghazni", 33.8300, 67.8500, r"ولسوالی\s+ناور"),
    # Kunduz
    ("Imam Sahib", "امام‌صاحب", "Kunduz", 37.1889, 68.9364, r"(امام‌صاحب|امام\s+صاحب)"),
    ("Dasht-e Archi", "دشت ارچی", "Kunduz", 37.1333, 69.1667, r"(دشت\s+ارچی|ارچی)"),
    ("Khanabad", "خان‌آباد", "Kunduz", 36.6825, 69.1156, r"(خان‌آباد|خان\s+آباد)"),
    ("Char Dara", "چهاردره", "Kunduz", 36.6800, 68.7500, r"(چهاردره|چاردره)"),
    ("Aliabad", "علی‌آباد", "Kunduz", 36.5200, 68.8900, r"(علی‌آباد|علی\s+آباد)"),
    # Badakhshan
    ("Wakhan", "واخان", "Badakhshan", 37.0500, 72.6500, r"واخان"),
    ("Jurm", "جرم", "Badakhshan", 36.8648, 70.8342, r"ولسوالی\s+جرم"),
    ("Baharak", "بهارک", "Badakhshan", 37.0000, 70.9000, r"بهارک"),
    ("Warduj", "وردوج", "Badakhshan", 36.9300, 71.1500, r"وردوج"),
    ("Ishkashim", "اشکاشم", "Badakhshan", 36.7000, 71.5667, r"اشکاشم"),
    ("Kishim", "کشم", "Badakhshan", 36.8167, 70.0833, r"ولسوالی\s+کشم"),
    ("Argo", "ارگو", "Badakhshan", 37.0500, 70.4500, r"ولسوالی\s+ارگو"),
    # Baghlan
    ("Andarab", "اندراب", "Baghlan", 35.6300, 69.2500, r"اندراب"),
    ("Baghlan-e Jadid", "بغلان مرکزی", "Baghlan", 36.1307, 68.7083, r"(بغلان\s+مرکزی|بغلان\s+جدید)"),
    ("Dushi", "دوشی", "Baghlan", 35.6100, 68.6800, r"ولسوالی\s+دوشی"),
    ("Khost wa Fereng", "خوست و فرنگ", "Baghlan", 35.9800, 69.6700, r"(خوست\s+و\s+فرنگ|فرنگ)"),
    ("Burka", "برکه", "Baghlan", 36.2200, 69.2200, r"ولسوالی\s+برکه"),
    # Bamyan
    ("Yakawlang", "یکاولنگ", "Bamyan", 34.7333, 66.9667, r"یکاولنگ"),
    ("Panjab", "پنجاب", "Bamyan", 34.3879, 67.0233, r"ولسوالی\s+پنجاب"),
    ("Waras", "ورس", "Bamyan", 34.2200, 66.9100, r"ولسوالی\s+ورس"),
    ("Kahmard", "کهمرد", "Bamyan", 35.3200, 67.6100, r"کهمرد"),
    ("Saighan", "سیغان", "Bamyan", 35.1800, 67.7000, r"سیغان"),
    ("Shibar", "شیبر", "Bamyan", 34.9000, 68.2500, r"ولسوالی\s+شیبر"),
    # Faryab
    ("Andkhoy", "اندخوی", "Faryab", 36.9529, 65.1238, r"اندخوی"),
    ("Qaisar", "قیصار", "Faryab", 35.6892, 64.2956, r"قیصار"),
    ("Almar", "المار", "Faryab", 35.8400, 64.5300, r"المار"),
    ("Pashtun Kot", "پشتون‌کوت", "Faryab", 35.8600, 64.7800, r"(پشتون‌کوت|پشتون\s+کوت)"),
    ("Shirin Tagab", "شیرین‌تگاب", "Faryab", 36.2300, 64.9000, r"(شیرین‌تگاب|شیرین\s+تگاب)"),
    # Takhar
    ("Rustaq", "رستاق", "Takhar", 37.1260, 69.8305, r"رستاق"),
    ("Khwaja Ghar", "خواجه‌غار", "Takhar", 37.0800, 69.4700, r"(خواجه‌غار|خواجه\s+غار)"),
    ("Ishkamish", "اشکمش", "Takhar", 36.3700, 69.3400, r"اشکمش"),
    ("Farkhar", "فرخار", "Takhar", 36.5700, 69.8500, r"فرخار"),
    ("Warsaj", "ورسج", "Takhar", 36.2200, 69.9800, r"ورسج"),
    # Farah
    ("Bala Buluk", "بالابلوک", "Farah", 32.4700, 62.5000, r"(بالابلوک|بالا\s+بلوک)"),
    ("Anar Dara", "اناردره", "Farah", 32.7587, 61.6540, r"(اناردره|انار\s+دره)"),
    ("Bakwa", "بکواه", "Farah", 32.2500, 63.0200, r"بکواه"),
    ("Pusht Rod", "پشت‌رود", "Farah", 32.5100, 62.1200, r"(پشت‌رود|پشت\s+رود)"),
    # Parwan & Panjshir & Kapisa
    ("Bagram", "بگرام", "Parwan", 34.9461, 69.2650, r"بگرام"),
    ("Ghorband", "غوربند", "Parwan", 34.9900, 68.7800, r"غوربند"),
    ("Salang", "سالنگ", "Parwan", 35.3100, 69.0400, r"سالنگ"),
    ("Jabal Saraj", "جبل‌السراج", "Parwan", 35.1183, 69.2378, r"(جبل‌السراج|جبل\s+السراج)"),
    ("Bazarak", "بازارک", "Panjshir", 35.3129, 69.5152, r"بازارک"),
    ("Dara (Panjshir)", "ولسوالی دره", "Panjshir", 35.2200, 69.6200, r"ولسوالی\s+دره"),
    ("Paryan", "پریان", "Panjshir", 35.6400, 70.0500, r"پریان"),
    ("Tagab", "تگاب", "Kapisa", 34.8550, 69.6492, r"تگاب"),
    ("Nijrab", "نجراب", "Kapisa", 34.9900, 69.6200, r"نجراب"),
    # Daykundi & Ghor & Wardak & Logar
    ("Shahristan", "شهرستان", "Daykundi", 33.7600, 66.5500, r"شهرستان"),
    ("Miramor", "میرامور", "Daykundi", 33.6200, 66.8100, r"میرامور"),
    ("Kijran", "کجران", "Daykundi", 33.2400, 65.4500, r"کجران"),
    ("Sangtakht", "سنگ‌تخت", "Daykundi", 34.0300, 66.1500, r"(سنگ‌تخت|سنگتخت)"),
    ("Lal wa Sarjangal", "لعل و سرجنگل", "Ghor", 34.5000, 66.3000, r"(لعل\s+و\s+سرجنگل|سرجنگل)"),
    ("Taywara", "تیوره", "Ghor", 33.5100, 64.4200, r"تیوره"),
    ("Shahrak", "شهرک", "Ghor", 34.1000, 64.3000, r"ولسوالی\s+شهرک"),
    ("Saydabad (Wardak)", "سیدآباد", "Wardak", 34.0500, 68.7200, r"(سیدآباد|سید\s+آباد)"),
    ("Jalrez", "جلریز", "Wardak", 34.4300, 68.6200, r"جلریز"),
    ("Chak", "چک وردک", "Wardak", 34.1100, 68.5800, r"(چک\s+وردک|ولسوالی\s+چک)"),
    ("Pul-e Alam", "پل‌علم", "Logar", 33.9953, 69.0227, r"(پل‌علم|پل\s+علم)"),
    ("Baraki Barak", "برکی‌برک", "Logar", 33.9674, 68.9492, r"(برکی‌برک|برکی\s+برک)"),
    ("Mohammad Agha", "محمدآغه", "Logar", 34.2200, 69.0600, r"(محمدآغه|محمد\s+آغه)"),
    # East / South-East / North-West / South
    ("Zurmat", "زرمت", "Paktia", 33.4378, 69.0277, r"زرمت"),
    ("Chamkani", "څمکنی", "Paktia", 33.8000, 69.8100, r"(څمکنی|سمکنی|چمکنی)"),
    ("Barmal", "برمل", "Paktika", 32.7200, 69.2500, r"برمل"),
    ("Giyan", "گیان", "Paktika", 32.9800, 69.3600, r"ولسوالی\s+گیان"),
    ("Urgun", "ارگون", "Paktika", 32.9411, 69.1800, r"ارگون"),
    ("Spera", "سپیره", "Khost", 33.2000, 69.5300, r"سپیره"),
    ("Tani", "تنی", "Khost", 33.1900, 69.8500, r"ولسوالی\s+تنی"),
    ("Pech / Manogi", "دره پیچ", "Kunar", 34.9300, 70.9200, r"(دره\s+پیچ|مانوگی)"),
    ("Qarghayi", "قرغه‌ای", "Laghman", 34.5500, 70.2300, r"(قرغه‌ای|قرغه\s+ای)"),
    ("Alishing", "علینگار و علیشنگ", "Laghman", 34.7700, 70.1800, r"(علیشنگ|علینگار)"),
    ("Bala Murghab", "بالامرغاب", "Badghis", 35.5833, 63.3333, r"(بالامرغاب|بالا\s+مرغاب)"),
    ("Qadis", "قادس", "Badghis", 34.8100, 63.4300, r"قادس"),
    ("Ab Kamari", "آبکمری", "Badghis", 35.0600, 62.9200, r"آبکمری"),
    ("Delaram", "دلارام", "Nimroz", 32.1600, 63.4300, r"دلارام"),
    ("Khash Rod", "خاشرود", "Nimroz", 31.5300, 62.7800, r"خاشرود"),
    ("Khas Uruzgan", "خاص ارزگان", "Uruzgan", 32.9300, 66.6800, r"خاص\s+ارزگان"),
    ("Deh Rawood", "دهراوود", "Uruzgan", 32.6200, 65.4700, r"دهراوود"),
    ("Shah Joy", "شاه‌جوی", "Zabul", 32.5100, 67.4100, r"(شاه‌جوی|شاه\s+جوی)"),
    ("Dara-i-Suf", "دره‌صوف", "Samangan", 35.8100, 67.2400, r"(دره‌صوف|دره\s+صوف)"),
    ("Khoram wa Sarbagh", "خرم و سارباغ", "Samangan", 35.9800, 67.9500, r"سارباغ"),
    ("Balkhab", "بلخاب", "Sar-e Pol", 35.5500, 66.4300, r"بلخاب"),
    ("Sayyad", "صیاد", "Sar-e Pol", 36.1200, 65.8100, r"ولسوالی\s+صیاد"),
    ("Sangcharak", "سانچارک", "Sar-e Pol", 35.9100, 66.4500, r"سانچارک"),
    ("Aqcha", "آقچه", "Jawzjan", 36.9050, 66.1834, r"آقچه"),
    ("Darzab", "درزاب", "Jawzjan", 35.9700, 65.3700, r"درزاب"),
    ("Qush Tepa", "قوش‌تپه", "Jawzjan", 36.2200, 65.5800, r"(قوش‌تپه|قوش\s+تپه)"),
    ("Barg-e Matal", "برگ‌متال", "Nuristan", 35.6700, 71.3300, r"(برگ‌متال|برگ\s+متال)"),
    ("Kamdesh", "کامدیش", "Nuristan", 35.4100, 71.3300, r"کامدیش"),
]

_PROVINCE_PATTERNS: List[Tuple[str, str, re.Pattern[str]]] = [
    (en, fa, re.compile(r"(?<![\u0600-\u06ff\u200c])(?:" + pat + r")(?![\u0600-\u06ff\u200c])", re.UNICODE))
    for en, fa, pat in AFGHAN_PROVINCES
]

_DISTRICT_PATTERNS: List[Tuple[str, str, str, float, float, re.Pattern[str]]] = [
    (en, fa, prov, lat, lon, re.compile(r"(?<![\u0600-\u06ff\u200c])(?:" + pat + r")(?![\u0600-\u06ff\u200c])", re.UNICODE))
    for en, fa, prov, lat, lon, pat in AFGHAN_DISTRICTS
]

_VIOLENCE_RE = re.compile(r"(انفجار|انتحاری|حمله|کشته|زخمی|درگیری|ماین|ترور|تیرباران|حمله هوایی|بمباران)")
_VIOLENT_EVENT_TYPES = {"suicide_attack", "explosion_ied", "assassination", "airstrike", "armed_clash"}


def match_districts(text: str) -> List[Tuple[str, str, str]]:
    """Return list of matched (district_en, district_fa, province_en) tuples from normalized text."""
    norm = normalize_dari(text)
    out: List[Tuple[str, str, str]] = []
    for en, fa, prov, _lat, _lon, pat in _DISTRICT_PATTERNS:
        if pat.search(norm):
            out.append((en, fa, prov))
    return out


def build_spatial_analysis(
    data_dir: Path = DEFAULT_DATA_DIR,
    df: Optional[pd.DataFrame] = None,
    events_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """A7: District-level gazetteer hotspots & province Coverage-vs-Events Gap Index (using A1)."""
    if df is None:
        df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles available for A7 spatial analysis.")

    df = df.reset_index(drop=True).copy()
    if "era" not in df.columns:
        df["era"] = np.where(
            (df["published_date_gregorian"].fillna("") >= "2021-08-15") | (df["year"] >= 2022),
            "post_2021",
            "pre_2021",
        )

    # Load A1 events database if available
    events_source = "a1_events_casualties"
    if events_df is None:
        ep = data_dir / "analysis" / "events_casualties" / "events.parquet"
        if ep.exists():
            events_df = pd.read_parquet(ep)
        else:
            events_source = "article_level_fallback"

    # ---- 1. District-level matching + Province article coverage ----
    dist_stats: Dict[str, Dict[str, Any]] = {
        en: {
            "district_en": en,
            "district_fa": fa,
            "province": prov,
            "lat": lat,
            "lon": lon,
            "article_count": 0,
            "violent_article_count": 0,
            "pre_2021_count": 0,
            "post_2021_count": 0,
        }
        for en, fa, prov, lat, lon, _ in AFGHAN_DISTRICTS
    }
    prov_article_counts: Dict[str, int] = {en: 0 for en, _, _ in AFGHAN_PROVINCES}
    prov_violent_articles: Dict[str, int] = {en: 0 for en, _, _ in AFGHAN_PROVINCES}
    prov_pre_articles: Dict[str, int] = {en: 0 for en, _, _ in AFGHAN_PROVINCES}
    prov_post_articles: Dict[str, int] = {en: 0 for en, _, _ in AFGHAN_PROVINCES}

    for r in df.itertuples(index=False):
        era = str(r.era)
        title = normalize_dari(str(r.title_norm or ""))
        body = normalize_dari(str(r.body_norm or ""))[:1500]
        head_text = f"{title} {body}"
        is_violent = bool(_VIOLENCE_RE.search(head_text))

        # Match provinces
        matched_provs: set[str] = set()
        for en, _fa, pat in _PROVINCE_PATTERNS:
            if pat.search(head_text):
                matched_provs.add(en)

        # Match districts (also implies parent province if not explicitly stated)
        for den, _dfa, dprov, _lat, _lon, dpat in _DISTRICT_PATTERNS:
            if dpat.search(head_text):
                st = dist_stats[den]
                st["article_count"] += 1
                if is_violent:
                    st["violent_article_count"] += 1
                if era == "pre_2021":
                    st["pre_2021_count"] += 1
                else:
                    st["post_2021_count"] += 1
                matched_provs.add(dprov)

        for p in matched_provs:
            prov_article_counts[p] = prov_article_counts.get(p, 0) + 1
            if is_violent:
                prov_violent_articles[p] = prov_violent_articles.get(p, 0) + 1
            if era == "pre_2021":
                prov_pre_articles[p] = prov_pre_articles.get(p, 0) + 1
            else:
                prov_post_articles[p] = prov_post_articles.get(p, 0) + 1

    dist_rows = list(dist_stats.values())
    dist_df = pd.DataFrame(dist_rows)
    total_dist_mentions = max(1, int(dist_df["article_count"].sum()))
    mean_d = float(dist_df["article_count"].mean())
    std_d = float(dist_df["article_count"].std(ddof=0)) or 1.0
    dist_df["share_of_district_mentions_pct"] = (dist_df["article_count"] / total_dist_mentions * 100.0).round(3)
    dist_df["violent_share_pct"] = (
        dist_df["violent_article_count"] / dist_df["article_count"].clip(lower=1) * 100.0
    ).round(2)
    dist_df["post_vs_pre_ratio"] = (
        (dist_df["post_2021_count"] + 1.0) / (dist_df["pre_2021_count"] + 1.0)
    ).round(3)
    dist_df["hotspot_zscore"] = ((dist_df["article_count"] - mean_d) / std_d).round(3)
    dist_df = dist_df.sort_values("article_count", ascending=False).reset_index(drop=True)

    # ---- 2. Province Coverage-vs-Events Gap Index (A1 integration) ----
    ev_by_prov: Dict[str, Dict[str, int]] = {}
    if events_df is not None and not events_df.empty and "province" in events_df.columns:
        for prov, grp in events_df.groupby("province"):
            p_str = str(prov)
            if p_str not in prov_article_counts:
                continue
            v_grp = grp[grp["event_type"].isin(_VIOLENT_EVENT_TYPES)] if "event_type" in grp.columns else grp
            c_grp = grp[grp["is_casualty_event"] == True] if "is_casualty_event" in grp.columns else grp.iloc[0:0]  # noqa: E712
            killed_sum = int(c_grp["killed_median"].dropna().sum()) if "killed_median" in c_grp.columns else 0
            ev_by_prov[p_str] = {
                "dedup_event_count": int(len(grp)),
                "violent_event_count": int(len(v_grp)),
                "casualty_event_count": int(len(c_grp)),
                "reported_killed_sum": killed_sum,
            }
    else:
        for en, _, _ in AFGHAN_PROVINCES:
            ev_by_prov[en] = {
                "dedup_event_count": int(prov_article_counts.get(en, 0)),
                "violent_event_count": int(prov_violent_articles.get(en, 0)),
                "casualty_event_count": 0,
                "reported_killed_sum": 0,
            }

    total_prov_articles = max(1, sum(prov_article_counts.values()))
    total_prov_events = max(1, sum(v["dedup_event_count"] for v in ev_by_prov.values()))
    total_prov_violent = max(1, sum(v["violent_event_count"] for v in ev_by_prov.values()))

    gap_rows: List[Dict[str, Any]] = []
    for en, fa, _ in AFGHAN_PROVINCES:
        lat, lon = PROVINCE_COORDS.get(en, (34.5, 67.7))
        art_n = int(prov_article_counts.get(en, 0))
        ev_info = ev_by_prov.get(en, {"dedup_event_count": 0, "violent_event_count": 0, "casualty_event_count": 0, "reported_killed_sum": 0})
        ev_n = int(ev_info["dedup_event_count"])
        v_ev_n = int(ev_info["violent_event_count"])
        cas_ev_n = int(ev_info["casualty_event_count"])
        killed_sum = int(ev_info["reported_killed_sum"])

        cov_share = (art_n / total_prov_articles) * 100.0
        ev_share = (ev_n / total_prov_events) * 100.0
        v_ev_share = (v_ev_n / total_prov_violent) * 100.0
        # Gap Index > 0: province receives MORE share of total coverage than its share of violent events (over-covered)
        # Gap Index < 0: province receives LESS share of total coverage than its share of violent events (under-covered)
        gap_idx = cov_share - v_ev_share
        art_per_ev = (art_n / ev_n) if ev_n > 0 else 0.0
        if gap_idx >= 1.5:
            gap_cat = "over_covered"
        elif gap_idx <= -1.0:
            gap_cat = "under_covered"
        else:
            gap_cat = "balanced"

        gap_rows.append(
            {
                "province": en,
                "province_fa": fa,
                "lat": lat,
                "lon": lon,
                "article_count": art_n,
                "pre_2021_articles": int(prov_pre_articles.get(en, 0)),
                "post_2021_articles": int(prov_post_articles.get(en, 0)),
                "dedup_event_count": ev_n,
                "violent_event_count": v_ev_n,
                "casualty_event_count": cas_ev_n,
                "reported_killed_sum": killed_sum,
                "articles_per_event": round(art_per_ev, 3),
                "coverage_share_pct": round(cov_share, 3),
                "event_share_pct": round(ev_share, 3),
                "violent_event_share_pct": round(v_ev_share, 3),
                "coverage_gap_index": round(gap_idx, 3),
                "gap_category": gap_cat,
            }
        )

    gap_df = pd.DataFrame(gap_rows).sort_values("coverage_gap_index", ascending=True).reset_index(drop=True)

    out_dir = analysis_dir("spatial", data_dir=data_dir)
    pq.write_table(pa.Table.from_pandas(dist_df, preserve_index=False), out_dir / "district_hotspots.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(gap_df, preserve_index=False), out_dir / "province_gap_index.parquet", compression="zstd")

    matched_districts = int((dist_df["article_count"] > 0).sum())
    most_undercovered = gap_df.sort_values("coverage_gap_index", ascending=True).head(10).to_dict(orient="records")
    most_overcovered = gap_df.sort_values("coverage_gap_index", ascending=False).head(10).to_dict(orient="records")

    summary = {
        "events_source": events_source,
        "gazetteer_districts_total": len(AFGHAN_DISTRICTS),
        "districts_detected_in_corpus": matched_districts,
        "total_district_mentions": int(dist_df["article_count"].sum()),
        "top_district_hotspots": dist_df.head(25).to_dict(orient="records"),
        "most_undercovered_provinces": most_undercovered,
        "most_overcovered_provinces": most_overcovered,
        "all_provinces_gap": gap_df.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cov = build_df_coverage_stats(df)
    meta = write_analysis_meta(
        name="spatial",
        method="Hotspot mapping with a curated gazetteer of 120+ districts in Afghanistan + province-level Coverage-vs-Events Gap Index integrating A1 deduplicated violent events",
        parameters={"gazetteer_size": len(AFGHAN_DISTRICTS), "events_source": events_source},
        n_articles=cov["n_articles"],
        date_range=cov["date_range"],
        outlets_covered=cov["outlets_covered"],
        sampling_caveat="Spatial counts reflect archived media mentions across the sampled Persian-language outlets in Afghanistan; rural or access-restricted districts are systematically under-reported in online news.",
        validation_status="none",
        limits_note="District gazetteer covers major districts in Afghanistan with Persian boundary guards to minimize homonym noise; ambiguous short district names require the 'ولسوالی' prefix, which favors precision over recall.",
        artifacts=["district_hotspots.parquet", "province_gap_index.parquet", "summary.json", "meta.json"],
        extra={
            "gazetteer_districts": len(AFGHAN_DISTRICTS),
            "districts_detected": matched_districts,
            "total_district_mentions": int(dist_df["article_count"].sum()),
        },
        data_dir=data_dir,
    )
    logger.info("A7 complete: %d/%d districts matched (%d mentions); gap index built over 34 provinces", matched_districts, len(AFGHAN_DISTRICTS), int(dist_df["article_count"].sum()))
    return {"summary": summary, "meta": meta}
