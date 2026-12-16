"""Numbers behind Explore > Charts and Explore > Network. Run again after adding articles (about a minute).

Every count is "articles that contain this name as a whole word", from a checked list of names. Nothing is guessed by a model.
Writes data/analysis/explore/{charts.json, network.json, mentions.parquet, articles.parquet}
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anaram.analytics import AFGHAN_PROVINCES, _dedup_articles_sql  # noqa: E402
from anaram.normalize import fa_word_regex  # noqa: E402

PEOPLE = [
    ("اشرف غنی", "Ashraf Ghani", "(محمد)?اشرف_غنی|جمهور_غنی|آقای_غنی"), ("عبدالله عبدالله", "Abdullah Abdullah", "عبدالله_عبدالله|داکتر_عبدالله|دکتر_عبدالله"), ("حامد کرزی", "Hamid Karzai", "کرزی"),
    ("هبت‌الله آخندزاده", "Hibatullah Akhundzada", "(ملا|مولوی|شیخ|ملاهبت)_هبت_الله|هبت_الله_آخند(زاده)?"), ("عبدالغنی برادر", "Abdul Ghani Baradar", "عبدالغنی_برادر|ملا_برادر"),
    ("امیرخان متقی", "Amir Khan Muttaqi", "امیر_خان_متقی"), ("سراج‌الدین حقانی", "Sirajuddin Haqqani", "سراج_الدین_حقانی"), ("محمدیعقوب مجاهد", "Mohammad Yaqoob", "(محمد_?یعقوب_مجاهد|ملا_(محمد_?)?یعقوب|مولوی_(محمد_?)?یعقوب)"),
    ("ذبیح‌الله مجاهد", "Zabihullah Mujahid", "ذبیح_الله_مجاهد"), ("سهیل شاهین", "Suhail Shaheen", "سهیل_شاهین"), ("ملا عمر", "Mullah Omar", "ملا_(محمد_)?عمر"), ("عباس استانکزی", "Abbas Stanikzai", "عباس_استانکزی|عباس_ستانکزی"),
    ("زلمی خلیلزاد", "Zalmay Khalilzad", "خلیل_?زاد"), ("عبدالرشید دوستم", "Abdul Rashid Dostum", "دوستم"), ("گلبدین حکمتیار", "Gulbuddin Hekmatyar", "حکمتیار|حکمت_یار"), ("محمد محقق", "Mohammad Mohaqiq", "محمد_محقق"),
    ("عطامحمد نور", "Atta Mohammad Noor", "عطا_?محمد_نور"), ("امرالله صالح", "Amrullah Saleh", "امرالله_صالح"), ("سرور دانش", "Sarwar Danish", "سرور_دانش"), ("حنیف اتمر", "Hanif Atmar", "حنیف_اتمر"),
    ("حمدالله محب", "Hamdullah Mohib", "حمدالله_محب"), ("صلاح‌الدین ربانی", "Salahuddin Rabbani", "صلاح_الدین_ربانی"), ("احمد مسعود", "Ahmad Massoud", "احمد_مسعود"), ("رحمت‌الله نبیل", "Rahmatullah Nabil", "رحمت_الله_نبیل"),
    ("اسماعیل خان", "Ismail Khan", "اسماعیل_خان"), ("کریم خلیلی", "Karim Khalili", "کریم_خلیلی"), ("فوزیه کوفی", "Fawzia Koofi", "فوزیه_کوفی"), ("حبیبه سرابی", "Habiba Sarabi", "حبیبه_سرابی"), ("سیما سمر", "Sima Samar", "سیما_سمر"),
    ("شهرزاد اکبر", "Shaharzad Akbar", "شهرزاد_اکبر"), ("ریچارد بنت", "Richard Bennett", "ریچارد_بن_?ت"), ("رزا اوتونبایوا", "Roza Otunbayeva", "(رزا|روزا)_او?ت[وا]?ن_?بایوا"),
    ("جو بایدن", "Joe Biden", "بایدن"), ("دونالد ترامپ", "Donald Trump", "ترامپ|ترمپ"), ("بارک اوباما", "Barack Obama", "اوباما"), ("ولادیمیر پوتین", "Vladimir Putin", "پوتین"), ("عمران خان", "Imran Khan", "عمران_خان"),
]
GROUPS = [
    ("طالبان", "Taliban", "طالبان"), ("داعش", "ISIS-K", "داعش"), ("القاعده", "Al-Qaeda", "القاعده"), ("تحریک طالبان پاکستان", "Pakistani Taliban (TTP)", "تحریک_طالبان_پاکستان|طالبان_پاکستانی|تی_تی_پی"),
    ("جبهه مقاومت ملی", "National Resistance Front", "جبهه_(ی_)?مقاومت(_ملی)?"), ("جبهه آزادی", "Freedom Front", "جبهه_(ی_)?آزادی"), ("حزب اسلامی", "Hezb-e Islami", "حزب_اسلامی"), ("جنبش روشنایی", "Enlightenment Movement", "جنبش_روشنایی"),
    ("سازمان ملل", "United Nations", "سازمان_ملل(_متحد)?"), ("یوناما", "UNAMA", "یوناما"), ("شورای امنیت ملل متحد", "UN Security Council", "شورای_امنیت_(سازمان_)?ملل(_متحد)?"), ("یونیسف", "UNICEF", "یونیسف"), ("برنامه جهانی غذا", "World Food Programme", "برنامه_(ی_)?جهانی_غذا"),
    ("ناتو", "NATO", "ناتو"), ("اتحادیه اروپا", "European Union", "اتحادیه_(ی_)?اروپا"), ("بانک جهانی", "World Bank", "بانک_جهانی"), ("دیده‌بان حقوق بشر", "Human Rights Watch", "دید(ه|ه_)?_?بان_حقوق_بشر"), ("عفو بین‌الملل", "Amnesty International", "عفو_بین_الملل"),
    ("مجلس نمایندگان", "Parliament", "مجلس_نماینده_?گان|ولسی_جرگه"), ("کمیسیون انتخابات", "Election Commission", "کمیسیون_(مستقل_)?انتخابات"), ("شورای عالی صلح", "High Peace Council", "شورای_عالی_(صلح|مصالحه)"),
    ("امنیت ملی", "Intelligence agency (NDS)", "(ریاست_)(عمومی_)?امنیت_ملی"), ("اردوی ملی", "Afghan army", "اردوی_ملی"), ("امر به معروف", "Vice and virtue ministry", "امر_به_معروف"), ("وزارت معارف", "Ministry of Education", "وزارت_معارف"), ("بانک مرکزی", "Central bank", "د_افغانستان_بانک|بانک_مرکزی"),
]
COUNTRIES = [
    ("امریکا", "United States", "امریکا|آمریکا|ایالات_متحده"), ("پاکستان", "Pakistan", "پاکستان"), ("ایران", "Iran", "ایران"), ("هند", "India", "هند|هندوستان"), ("چین", "China", "چین"), ("روسیه", "Russia", "روسیه"), ("قطر", "Qatar", "قطر|دوحه"),
    ("تاجیکستان", "Tajikistan", "تاجیکستان"), ("ازبکستان", "Uzbekistan", "ازبکستان|اوزبیکستان|ازبیکستان"), ("ترکمنستان", "Turkmenistan", "ترکمنستان"), ("ترکیه", "Turkey", "ترکیه"), ("عربستان سعودی", "Saudi Arabia", "عربستان(_سعودی)?"),
    ("آلمان", "Germany", "آلمان|جرمنی"), ("بریتانیا", "United Kingdom", "بریتانیا|انگلستان"), ("امارات", "UAE", "امارات_متحده"),
]
THEMES = [
    ("حمله و جنگ", "War and attacks", "انفجار|حمله|حملات|انتحاری|درگیری|کشته|ماین"), ("زنان و دختران", "Women and girls", "زنان|دختران|بانوان"), ("معارف و تحصیل", "Schools and universities", "مکتب|مکاتب|معارف|دانشگاه|پوهنتون|دانش_آموزان?|دانشجویان|کانکور"),
    ("صلح و مذاکره", "Peace talks", "صلح|مذاکرات|مذاکره|آتش_بس"), ("انتخابات", "Elections", "انتخابات|رای_دهندگان|رأی_دهندگان"), ("اقتصاد و کار", "Economy and jobs", "اقتصاد|اقتصادی|تجارت|صادرات|واردات|بیکاری|قیمت|مالیات|بودجه"),
    ("مهاجرت", "Migration", "مهاجر|مهاجران|مهاجرین|مهاجرت|پناهندگان|پناه_جویان|پناهجویان|اخراج"), ("صحت", "Health", "صحت|صحی|شفاخانه|کرونا|واکسین|بیماری|پولیو"), ("فقر و کمک", "Hunger and aid", "کمک_های_بشردوستانه|کمک_های_بشری|گرسنگی|فقر|سوءتغذیه|سوء_تغذیه|بشردوستانه"),
    ("خبرنگاران و رسانه‌ها", "Journalists and media", "خبرنگار|خبرنگاران|رسانه_ها|آزادی_بیان"), ("زلزله، سیل و خشک‌سالی", "Earthquakes, floods, drought", "زلزله|زمین_لرزه|سیلاب|سیلاب_ها|خشک_سالی|خشکسالی"), ("بازداشت و زندان", "Arrests and prisons", "بازداشت|زندان|زندانیان|شلاق|شکنجه"),
]
GAP = "[\\s‌]*"


def rx(p: str) -> str:
    return fa_word_regex(p.replace("_?", "\x00").replace("_", GAP).replace("\x00", GAP))


items = [(f"p{i}", "person", *x) for i, x in enumerate(PEOPLE)] + [(f"g{i}", "group", *x) for i, x in enumerate(GROUPS)] + [(f"c{i}", "country", *x) for i, x in enumerate(COUNTRIES)]
items = [(a, b, c, d, rx(e)) for a, b, c, d, e in items] + [(f"v{i}", "province", fa, en, pat) for i, (en, fa, pat) in enumerate(AFGHAN_PROVINCES)]
themes = [(f"t{i}", "theme", fa, en, rx(p)) for i, (fa, en, p) in enumerate(THEMES)]

out = ROOT / "data/analysis/explore"
out.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.execute(f"""CREATE TABLE a AS SELECT article_id, outlet, published_date_gregorian[:10] AS d, title_norm AS title, original_url AS url,
  regexp_replace(title_norm || ' . ' || body_norm, '(میدان|فرودگاه)[^.؛]{{0,25}}کرزی', ' ', 'g') AS t FROM ({_dedup_articles_sql(ROOT / 'data')}) WHERE published_date_gregorian >= '2014-01-01'""")
con.execute("CREATE TABLE m (article_id VARCHAR, id VARCHAR, lead BOOLEAN)")
for id_, kind, _, _, pat in items + themes:
    p = pat.replace("'", "''")
    if kind == "theme":  # a theme counts only when the headline or opening is about it
        con.execute(f"INSERT INTO m SELECT article_id, '{id_}', true FROM a WHERE regexp_matches(substr(t, 1, 350), '{p}')")
    else:
        con.execute(f"INSERT INTO m SELECT article_id, '{id_}', regexp_matches(substr(t, 1, 1200), '{p}') FROM a WHERE regexp_matches(t, '{p}')")
years = list(range(2014, 2027))
tot = dict(con.execute("SELECT d[:4]::int, count(*) FROM a GROUP BY 1").fetchall())
con.execute("CREATE TABLE y AS SELECT id, d[:4]::int AS y, count(*) n FROM m JOIN a USING(article_id) GROUP BY 1, 2")
CUT = "2021-08-15"
eras = dict(con.execute(f"SELECT d >= '{CUT}', count(*) FROM a GROUP BY 1").fetchall())
era_n = {(i, e): n for i, e, n in con.execute(f"SELECT id, d >= '{CUT}', count(*) FROM m JOIN a USING(article_id) GROUP BY 1, 2").fetchall()}
by = {}
for i, y, n in con.execute("SELECT * FROM y").fetchall():
    by.setdefault(i, {})[y] = n
rows = [{"id": i, "type": k, "fa": fa, "en": en, "n": [by.get(i, {}).get(y, 0) for y in years], "before": round(100 * era_n.get((i, False), 0) / eras[False], 3), "after": round(100 * era_n.get((i, True), 0) / eras[True], 3)}
        for i, k, fa, en, _ in items + themes]
(out / "charts.json").write_text(json.dumps({"years": years, "totals": [tot.get(y, 0) for y in years], "articles": sum(tot.values()), "split": CUT, "items": rows}, ensure_ascii=False), encoding="utf-8")

# Network: who appears together in the headline or opening. Strength = shared articles compared with how often each appears alone, so big names do not swallow everything.
PERIODS = [("all", "2014-01-01", "2026-12-31"), ("a", "2014-01-01", "2017-12-31"), ("b", "2018-01-01", "2021-08-14"), ("c", CUT, "2026-12-31")]
names = {i: (k, fa, en) for i, k, fa, en, _ in items}
links, sizes = {}, {}
for key, lo, hi in PERIODS:
    con.execute(f"CREATE OR REPLACE TABLE w AS SELECT article_id, id FROM m JOIN a USING(article_id) WHERE lead AND id[1] <> 't' AND d BETWEEN '{lo}' AND '{hi}'")
    size = dict(con.execute("SELECT id, count(*) FROM w GROUP BY 1").fetchall())
    pairs = [(s, t, n, n / (size[s] * size[t]) ** 0.5) for s, t, n in con.execute("SELECT x.id, z.id, count(*) FROM w x JOIN w z ON x.article_id = z.article_id AND x.id < z.id GROUP BY 1, 2 HAVING count(*) >= 5").fetchall()]
    best = {}
    for p in pairs:
        best.setdefault(p[0], []).append(p)
        best.setdefault(p[1], []).append(p)
    keep = {(p[0], p[1]): p for v in best.values() for p in sorted(v, key=lambda p: -p[3])[:6]}
    links[key] = [[s, t, n, round(c, 4)] for s, t, n, c in sorted(keep.values(), key=lambda p: -p[3])]
    sizes[key] = size
ids = [i for i in names if sizes["all"].get(i, 0) >= 20 and any(i in (l[0], l[1]) for l in links["all"])]

# One fixed 3D position for each name, so that changing the period shows what really changed
pos = {i: k for k, i in enumerate(ids)}
rng = np.random.default_rng(4)
P = rng.normal(size=(len(ids), 3))
E = [(pos[s], pos[t], c) for s, t, n, c in links["all"] if s in pos and t in pos]
I, J, W = np.array([e[0] for e in E]), np.array([e[1] for e in E]), np.array([e[2] for e in E]) ** 0.5
for step in range(900):
    D = P[:, None] - P[None]
    r2 = (D ** 2).sum(-1) + 0.02
    F = (D / r2[..., None] ** 1.0).sum(1) * 0.055 - P * 0.16
    pull = (P[J] - P[I]) * W[:, None] * 0.75
    np.add.at(F, I, pull)
    np.add.at(F, J, -pull)
    P += np.clip(F, -0.3, 0.3) * (0.35 * (1 - step / 900) + 0.02)
P -= P.mean(0)
P /= np.quantile(np.linalg.norm(P, axis=1), 0.95)
R = np.array([4 + 17 * (sizes["all"].get(i, 0) / max(sizes["all"].values())) ** 0.5 for i in ids]) / 235
for _ in range(200):  # no circle may hide another one
    D = P[:, None] - P[None]
    dist = np.linalg.norm(D, axis=-1) + np.eye(len(ids)) * 9
    short = np.clip((R[:, None] + R[None]) * 1.9 + 0.03 - dist, 0, None)
    P += (D / dist[..., None] * short[..., None] * 0.5).sum(1) * 0.6
nodes = [{"id": i, "type": names[i][0], "fa": names[i][1], "en": names[i][2], "pos": [round(float(v), 3) for v in P[pos[i]]], "n": {k: sizes[k].get(i, 0) for k, _, _ in PERIODS}} for i in ids]
links = {k: [l for l in v if l[0] in pos and l[1] in pos] for k, v in links.items()}
(out / "network.json").write_text(json.dumps({"nodes": nodes, "links": links, "periods": {k: [a, b] for k, a, b in PERIODS}}, ensure_ascii=False), encoding="utf-8")
con.execute(f"COPY (SELECT id, lead, article_id, outlet, d, title, url FROM m JOIN a USING(article_id) ORDER BY id, d DESC) TO '{out / 'mentions.parquet'}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 20000)")
(out / "articles.parquet").unlink(missing_ok=True)
(out / "meta.json").write_text(json.dumps({"name": "explore", "method": "Whole-word counts of a checked list of names and theme words", "n_articles": sum(tot.values())}, ensure_ascii=False))
print(sum(tot.values()), "articles,", len(nodes), "names,", {k: len(v) for k, v in links.items()}, {f.name: f.stat().st_size // 1024 for f in out.iterdir()})
