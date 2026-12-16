"""English -> Afghan Persian query translation without a language model.

1. LEXICON: news vocabulary. First Persian form is the main one; others are real alternatives used by the outlets.
2. NameIndex: proper names are matched to words that actually occur in the archive by consonant skeleton
   ("Taloqan" -> «تالقان», "Baradar" -> «برادر»), so new names work without editing a list.

Words that resolve to nothing are returned as `unresolved` so the caller can tell the user instead of silently dropping them.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_RAW = """
accident,crash=حادثه ترافیکی/تصادم
accuse,accused,accusation,accusations,allegation=متهم/اتهام
activist,activists=فعال/فعالان
address=آدرس
adviser,advisor=مشاور
agreement,deal,accord=توافق‌نامه/توافق
agriculture,farming=زراعت
aid,assistance,relief=کمک/کمک‌ها
air strike,airstrike,airstrikes,air strikes=حمله هوایی
airport=میدان هوایی
alcohol=الکول
ambassador,envoy=سفیر
ambush=کمین
amnesty=عفو عمومی
animal,animals=حیوانات
anniversary=سالگرد
appoint,appointed,appointment=تعیین/تقرر
apricot=زردآلو
archaeology,archaeological,ancient=باستانی
army,military,troops,forces,soldiers,soldier=نیروهای نظامی/سربازان/اردو
arrest,arrested,arrests,detain,detained,detention,detentions=بازداشت
art,artist,artists,painter,painting,paint,paints=نقاشی/هنرمند
assassination,assassinated,assassinate=ترور
assembly=مجلس
astronaut=فضانورد
asylum,asylum seekers=پناهجویان/پناهندگی
attack,attacks,attacked,assault=حمله
attorney general,prosecutor=لوی سارنوال/دادستانی
aviation,flight,flights,airline=پرواز/هوانوردی
ban,banned,bans,prohibit,prohibited,prohibition=ممنوعیت/ممنوع
bank,banks,banking=بانک
bazaar,market,markets=بازار
beard=ریش
beauty salon,beauty salons=آرایشگاه
bird,birds=پرندگان
blast,blasts,explosion,explosions,bombing,bombings,explode,exploded=انفجار
body,bodies,corpse=جسد/اجساد
bomb,bombs=بمب
book,books=کتاب
border,borders,crossing=مرز/گذرگاه
boy,boys=پسر
bribe,bribery=رشوت
bridge,bridges=پل
budget=بودجه
building,buildings,housing,house,houses,homes,home=منزل/خانه
burn,burned,burnt,fire,fires=آتش‌سوزی/سوختن
bus,buses=بس
businessman,businessmen,trader,traders,merchant,merchants=تاجران/بازرگانان
cabinet=کابینه
camp,camps=کمپ
cancer=سرطان
candidate,candidates=نامزد/نامزدان
capital=پایتخت
carpet,carpets=قالین
casualties,casualty=تلفات
ceasefire,truce=آتش‌بس
census=نفوس‌شماری
charity=خیریه
child,children,kids=کودک/کودکان/اطفال
child marriage=کودک‌همسری
child soldier,child soldiers=کودک‌سرباز/سرباز کودکان
chinese,china=چین/چینی
cholera=کولرا
church=کلیسا
cinema,film,films,movie=سینما/فلم
civil servant,civil servants,government employees=کارمندان دولتی
civil society=جامعه مدنی
civilian,civilians=غیرنظامی/غیرنظامیان
clash,clashes,fighting,battle,conflict=درگیری/جنگ
climate change,climate=تغییر اقلیم/اقلیم
clinic=کلینیک
coal=زغال‌سنگ
cold,snow,avalanche=برف/برف‌کوچ
collapse,collapsed=سقوط/فروریختن
commander,commanders=فرمانده
commission=کمیسیون
commissioner,commissioners=کمیشنران/عضو کمیسیون
committee=کمیته
company,companies,firm=شرکت/شرکت‌ها
complain,complaint,complaints=شکایت
condemn,condemned,condemnation=محکوم کرد/تقبیح
conference,summit,meeting,talks=نشست/کنفرانس
constitution=قانون اساسی
construction,build,built=ساخت/اعمار
copper=مس
corona,coronavirus,covid,covid-19=کرونا
corruption,embezzlement=فساد/اختلاس
cotton=پنبه
council=شورا
country,countries=کشور/کشورها
couple,couples=زوج
court,courts,judge,judges,tribunal=محکمه/دادگاه/قاضی
crime,crimes,criminal=جرم/جرایم
crisis=بحران
criticise,criticize,criticized,criticism=انتقاد
culture,cultural=فرهنگ/فرهنگی
currency=پول افغانی
dam,dams=بند
death,deaths,die,died,dead=جان باخت/کشته/مرگ
debt=قرض/بدهی
decree,decrees,order=فرمان
defense,defence=دفاع
democracy=دموکراسی
dengue=دنگی
deport,deported,deportation,deportations,expel,expelled=اخراج/اخراج اجباری
deputy=معاون
destroy,destroyed,destruction=تخریب
development=توسعه/انکشاف
dialogue,negotiation,negotiations,negotiate=مذاکرات/گفتگو
diplomat,diplomats,diplomatic=دیپلمات/دیپلماتیک
disability,disabled=معلول/معلولیت
disappear,disappeared,missing=ناپدید
disaster=رویداد طبیعی/فاجعه
disease,illness=بیماری
displaced,displacement,idp,idps=بی‌جاشده/آواره
district,districts=ولسوالی
divorce=طلاق/تفریق
doctor,doctors,physician=داکتر/داکتران
dollar,dollars=دالر
donate,donated,donation=کمک کرد
donor,donors=تمویل‌کننده
drone,drones=پهپاد
drought,droughts=خشکسالی
drug,drugs,narcotics=مواد مخدر
earthquake,earthquakes,quake=زلزله
economy,economic=اقتصاد/اقتصادی
education=آموزش/معارف/تحصیل
election,elections,electoral=انتخابات
electricity,power=برق
embassy,embassies=سفارت
employment,jobs,job,work=کار
energy=انرژی
engineer=انجنیر
environment=محیط زیست
epidemic,outbreak=شیوع
ethnic,ethnicity=قومی
europe,european union,eu=اتحادیه اروپا/اروپا
evacuate,evacuation=تخلیه
evict,eviction=کوچ اجباری
execute,executed,execution,executions=اعدام
exile=تبعید
export,exports=صادرات
extort,extorting,extortion=باج‌گیری/اخاذی
factory,factories=فابریکه/کارخانه
family,families=خانواده/خانواده‌ها
famine,hunger,starvation=گرسنگی/قحطی
farmer,farmers=دهقانان
finance,financial=مالی/مالیه
flag,flags=پرچم/بیرق
flee,fled,escape,escaped=فرار
flog,flogged,flogging,lashes,whipping=شلاق
flood,floods,flooding=سیلاب
food=غذا/مواد غذایی
football,soccer=فوتبال
foreign=خارجی/خارجه
foreign minister,foreign ministry=وزیر خارجه/وزارت خارجه
former=پیشین/سابق
freedom=آزادی
relation,relations,relationship,ties=روابط
cultivation=کشت
production,output=تولید
poppy cultivation,opium cultivation=کشت کوکنار/کشت تریاک
freedom of expression,freedom of speech,free speech,free expression=آزادی بیان
freedom of the press,media freedom,freedom of the media,freedom of media=آزادی رسانه‌ها/آزادی مطبوعات
access to information,right to information,freedom of information=دسترسی به اطلاعات/حق دسترسی به اطلاعات
information=اطلاعات/معلومات
expression=بیان
censorship,censor,censored=سانسور
situation,condition,conditions=وضعیت
fruit,fruits=میوه
fuel,petrol,oil=تیل/نفت
fund,funding,funds=صندوق/بودجه
funeral=جنازه
gas=گاز
gemstone,gemstones,emerald,emeralds,lapis=سنگ‌های قیمتی/زمرد/لاجورد
general=جنرال
girl,girls=دختران/دختر
gold=طلا
government=حکومت/دولت
governor,governors=والی
grape,grapes,raisin=انگور/کشمش
guard,guards,bodyguards=نگهبان/محافظ
gunman,gunmen=تفنگ‌دار/مردان مسلح
health=صحت/صحی
heritage=میراث فرهنگی
hijab,burqa,veil=حجاب/برقع
historic,historical,history=تاریخ/تاریخی
hospital,hospitals=شفاخانه
hostage,hostages,kidnap,kidnapped,kidnapping,abduct,abducted,abduction=ربوده/اختطاف
hotel=هوتل
human rights=حقوق بشر
human rights watch=دیده‌بان حقوق بشر
humanitarian=بشردوستانه
import,imports=واردات
income=درآمد
independence=استقلال
inflation,prices,price=قیمت/تورم
inject,injection,vaccine,vaccines,vaccination,vaccinate=واکسین
injured,injure,injuries,wounded,wound=زخمی
insurance=بیمه
insurgent,insurgents,militants,fighters=جنگ‌جویان/مخالفان مسلح
intelligence,nds=امنیت ملی/استخبارات
interior ministry,interior minister=وزارت داخله/وزیر داخله
internet=انترنت
interpreter,interpreters,translator=ترجمان
interview=مصاحبه/گفت‌وگو
invest,investment=سرمایه‌گذاری
investigate,investigation=تحقیق/بررسی
iranian,iran=ایران
iron=آهن
irrigation,water,canal=آب/کانال
isis,isis-k,isil,iskp,islamic state,daesh=داعش
japanese,japan=جاپان
journalist,journalists,reporter,reporters=خبرنگار/خبرنگاران
justice=عدالت
kill,killed,killing,killings,murder,murdered=کشته/قتل
labour,labor,worker,workers,employee,employees,staff=کارگران/کارمندان
land=زمین
landmine,landmines,mine blast=ماین
language=زبان
law,laws,legal=قانون
lawyer,lawyers=وکیل مدافع
leader,leaders=رهبر
library=کتابخانه
livestock,poultry,chicken farm=مواشی/مرغداری
loya jirga,jirga=لویه جرگه
marriage,marry,wedding,weddings=ازدواج/عروسی
mass wedding=عروسی دسته‌جمعی
mayor,municipality=شهردار/شاروالی
medical,medicine,medicines=دارو/ادویه/طبی
member,members=عضو
mental health=صحت روانی
merger=ادغام
meth,methamphetamine=شیشه
migrant,migrants,migration=مهاجر/مهاجران
military base,base,bases,bagram=پایگاه/پایگاه نظامی
mine,mines,mining,miner,miners=معدن/معادن
minister,ministers=وزیر/وزیران
ministry=وزارت
minority,minorities=اقلیت
missile,missiles,rocket,rockets=راکت
money,cash=پول
mortality,maternal=مرگ‌ومیر مادران
mosque,mosques=مسجد
mother,mothers,pregnant=مادر/حامله
mullah,cleric,clerics,ulema=ملا/علما
museum=موزیم
music,musician,musicians,singer=موسیقی/آوازخوان
nationality,citizenship=تابعیت
nomad,nomads,kuchi,kuchis=کوچی/کوچی‌ها
nuclear=هسته‌ای
nurse,nurses,midwife,midwives=نرس/قابله
olympic,olympics=المپیک
opium,poppy,heroin=کوکنار/تریاک
opposition=اپوزیسیون/مخالفان
orphan,orphans=یتیم
pakistani,pakistan=پاکستان
palace,arg=ارگ
parliament,mp,mps,lawmaker,lawmakers=مجلس نمایندگان/پارلمان
party,parties=حزب/احزاب
passport,passports,visa,visas=پاسپورت/ویزا
peace=صلح
penguin=پنگوئن
pension,pensions,retiree,retirees=متقاعدان/حقوق تقاعد
pharmaceutical,pharmacy,drug companies=داروسازی/دوافروشی
poem,poet,poetry,poets=شعر/شاعر
police=پولیس
polio=پولیو
political,politics,politician=سیاسی/سیاست‌مدار
poll,survey=نظرسنجی/سروی
pollution=آلودگی هوا
poor,poverty=فقر
port=بندر
president,presidential=رییس‌جمهور/ریاست‌جمهوری
press,press freedom=آزادی مطبوعات/آزادی رسانه‌ها
prime minister=نخست‌وزیر/رییس‌الوزرا
print,printing,printing house=مطبعه/چاپ
prison,prisons,prisoner,prisoners,jail=زندان/زندانیان
prisoner release,release,released,free,freed=رها/آزاد
private=خصوصی
profession=مسلک
professor,lecturer=استاد پوهنتون/استاد دانشگاه
project,projects=پروژه
protest,protests,protesters,demonstration,demonstrations=تظاهرات/اعتراض/معترضان
public=عامه/عمومی
railway,railroad,train=راه‌آهن/خط آهن
rain,rainfall=باران/بارندگی
rape,sexual=تجاوز/جنسی
real estate,apartment,apartments=واحد مسکونی/آپارتمان
recognise,recognize,recognition,recognized=به رسمیت شناختن/رسمیت
reconstruction=بازسازی
recruit,recruited,recruitment=استخدام/جذب
red cross=صلیب سرخ
reform,reforms=اصلاحات
refugee,refugees=پناهنده/مهاجر/پناهجو
religion,religious=دینی/مذهبی
religious school,religious schools,madrasa,madrassa,madrasas=مدرسه دینی/مدارس دینی
reopen,reopened,reopening=بازگشایی
resident,residents,locals=باشندگان/باشنده‌گان
resign,resigned,resignation=استعفا
resistance,nrf,national resistance front=جبهه مقاومت
responsible,responsibility=مسئولیت/مسوولیت
restriction,restrictions=محدودیت
return,returned,returnee,returnees=عودت‌کننده/بازگشت‌کننده/بازگشت
road,roads,highway=جاده/سرک/شاهراه
robbery,theft,thief,thieves,steal=سرقت/دزدی
roof=سقف
russian,russia=روسیه/روسی
saffron=زعفران
salary,salaries,wages=معاش/معاشات
sanction,sanctions=تحریم
saudi,saudi arabia=عربستان/عربستان سعودی
scholarship,scholarships=بورسیه
school,schools=مکتب/مکاتب
security=امنیت/امنیتی
security council=شورای امنیت
senate,senator=مشرانو جرگه/سناتور
shelter=سرپناه
shia,shiite,hazara,hazaras=هزاره/شیعه
shoot,shooting,shot,gunfire=تیراندازی/شلیک
shop,shops,shopkeeper,shopkeepers=دکان‌داران/دکان
sikh,sikhs,hindu,hindus=سیک/هندو
smuggle,smuggled,smuggling,trafficking=قاچاق
social media,facebook,twitter=شبکه‌های اجتماعی/فیسبوک
speech=سخنرانی
spokesman,spokesperson,spokeswoman=سخنگو/سخن‌گو
sport,sports,athlete,athletes,cricket=ورزش/ورزشکاران/کریکت
stadium=ورزشگاه/استدیوم
statistics,figures,data=آمار/ارقام
strike,strikes=اعتصاب
student,students,pupil,pupils=دانشجویان/شاگردان/دانش‌آموزان
suicide,suicides=خودکشی
suicide attack,suicide attacks,suicide bombing,suicide bomber,sucide attacks=انتحاری
supreme court=دادگاه عالی/ستره محکمه
sweden,swedish=سویدن
taliban=طالبان
tax,taxes,customs=مالیات/گمرک
teacher,teachers=آموزگاران/معلمان
telecom,telecommunications=مخابرات
television,tv=تلویزیون
terrorism,terrorist,terrorists=تروریزم/تروریستی/تروریستان
torture,tortured=شکنجه
tourism,tourist,tourists=گردشگری/جهانگرد
trade,commerce,transit=تجارت/ترانزیت
training=آموزش
transfer=انتقال
transparency,transparent=شفافیت
travel,trip,visit,visited=سفر
treaty=معاهده/پیمان
trial=محاکمه
tuberculosis,tb=توبرکلوز
tunnel,salang=تونل/سالنگ
turkish,turkey=ترکیه
unemployment,unemployed=بیکاری
unhcr=کمیساریای عالی سازمان ملل در امور مهاجرین
unicef=یونیسف
united nations,un=سازمان ملل
unama=یوناما
ocha=اوچا
united states,us,u.s.,usa,america,american,washington=امریکا/ایالات متحده
university,universities=دانشگاه/پوهنتون
uzbek,uzbekistan=ازبکستان
victim,victims=قربانی/قربانیان
village,villages,villagers=قریه/روستا
violence,abuse,abused=خشونت/بدرفتاری
volcano,volcanic,eruption=آتشفشان
vote,votes,voter,voters,ballot=رای/رای‌دهندگان
war,wars=جنگ
warlord=جنگ‌سالار
weapon,weapons,arms=سلاح/اسلحه
wheat,flour,bread=گندم/آرد/نان
white house=کاخ سفید/قصر سفید
who,world health organization=سازمان صحی جهان/سازمان جهانی صحت
wife,husband=همسر/شوهر
withdraw,withdrawal,withdrawn=خروج
woman,women,female=زن/زنان
women's rights,women rights=حقوق زنان
world bank=بانک جهانی
world cup=جام جهانی
world food programme,wfp=برنامه جهانی غذا
youth,young=جوانان/جوان
australian,australia=استرالیا
austrian,austria=اتریش
british,britain,uk,england=بریتانیا/انگلستان
canadian,canada=کانادا
french,france,paris=فرانسه
german,germany=آلمان/جرمنی
indian,india=هند
nato=ناتو
norwegian,norway,oslo=ناروی
qatar,qatari,doha=قطر/دوحه
tajik,tajikistan=تاجیکستان
ukraine=اوکراین
emirates,uae,dubai=امارات
islamabad=اسلام‌آباد
metro,subway=مترو
satellite=ماهواره
space,spacecraft,space station=فضا/فضایی
submarine,submarines,navy,ship=زیردریایی/کشتی
tsunami,dinosaur,penguins=سونامی/دایناسور
nobel=جایزه نوبل
prize,award=جایزه
queen,king=ملکه/شاه
train high-speed,high-speed train=قطار سریع‌السیر
skyscraper=آسمان‌خراش
extra,additional=اضافی
detect,detected,diagnosis,diagnose=تشخیص
omicron=اومیکرون
system=نظام/سیستم
plan=طرح/برنامه
harvest=حاصلات
extract,extraction=استخراج
shoe,clothes,clothing=لباس
anonymous=نام مستعار
girls education,girls' education,girl's education,female education,girls schooling=تحصیل دختران/آموزش دختران
targeted killing,targeted killings=ترور/قتل‌های هدفمند
attorney=وکیل
peace talks,peace negotiation,peace negotiations,peace process=مذاکرات صلح/گفتگوهای صلح
peace agreement,peace deal=توافق‌نامه صلح
weekly cabinet,cabinet meeting=کابینه
development project,development projects=پروژه انکشافی/پروژه
ministry of finance,finance minister,minister of finance=وزارت مالیه/وزیر مالیه
high peace council=شورای عالی صلح
chocolate,recipe=چاکلیت/دستور پخت
hamle,hamla,hamlah=حمله
entekhabat,intikhabat=انتخابات
zalzala,zelzele=زلزله
solh=صلح
"""

# words that carry no search meaning (kept out of both translation and the unresolved list)
_IGNORE = set("""a an the of in on at to for from by with without about into over under between and or but not no yes is are was were be been being do does did
have has had will would can could should shall may might must what when where who whom whose which why how many much more most less least than then
that this these those there here it its they them their he she his her him we our you your i me my if as so such also only just very any all some each every
other another new old big small main major important key good best worst top first last latest recent recently current currently now today ago before after
since until during while again still already ever never say says said saying tell told give gave given show shows get got make made take took
according report reports reported reporting reportedly story stories article articles news coverage cover covered covering mention mentions mentioned
summarize summary describe description explain list name names named happen happened happening event events thing things way ways people person persons
number numbers count total amount statement reaction respond response responded ask asked asking write wrote written please find know known
year years month months week weeks day days date time times early late january february march april june july august september october november december
afghanistan afghan afghans archive anaram media outlet outlets newspaper newspapers etilaatroz tolonews hasht-e hasht subh 8am bbc pajhwok azadi persian dari
province provinces city cities town area region local national international global around across near close based using use used due because cause caused causes
become became begin began start started end ended stop stopped continue left leave attend attended handed handing hand send sent put set go went come came arrive arrived
would-be per via vs versus compare compared difference differences between change changed changes changing rise rose fell fall high low large long short
treated treatment treat want wanted need needs needed help helped force forced forcing allow allowed oppose opposed opposing depend depends choose chosen chose
replace replaced register registered document documented document's agency same different own both few several policy brief overview profile past decade decades century one two three four five six seven eight nine ten twelve twenty few nowadays present presently develop developed
developing evolve evolved improve improved improving worsen worsened progress progressed greatest least uphold upheld over under far better worse regions""".split())


def _build_lexicon() -> Dict[str, List[str]]:
    lex: Dict[str, List[str]] = {}
    for line in _RAW.strip().splitlines():
        left, right = line.split("=")
        fa = [w.strip() for w in right.split("/") if w.strip()]
        for en in left.split(","):
            lex[en.strip()] = fa
    return lex


LEXICON = _build_lexicon()
_PHRASES = sorted((k for k in LEXICON if " " in k), key=len, reverse=True)

# ------------------------------------------------------------------ transliteration by consonant skeleton
_FA2SK = {
    "ب": "B", "پ": "P", "ت": "T", "ط": "T", "ث": "S", "س": "S", "ص": "S", "ج": "J", "ژ": "J", "چ": "C", "ح": "H", "ه": "H", "خ": "X",
    "د": "D", "ذ": "Z", "ز": "Z", "ض": "Z", "ظ": "Z", "ر": "R", "ش": "#", "غ": "G", "گ": "G", "ق": "K", "ک": "K", "ف": "F", "ل": "L",
    "م": "M", "ن": "N",
}
_FA2LAT = {**{k: v.lower() for k, v in _FA2SK.items()}, "ش": "sh", "چ": "ch", "خ": "kh", "غ": "gh", "ق": "q", "ا": "a", "آ": "a", "و": "u", "ی": "i", "ع": "a", "ئ": "i", "ؤ": "u", "أ": "a"}


def fa_skeleton(word: str) -> str:
    w = re.sub(r"[‌\s]", "", word)
    if len(w) > 2 and w.endswith("ه"):  # silent final heh (e.g. «هرات» keeps, «عنابه» drops)
        w = w[:-1]
    s = "".join(_FA2SK.get(ch, "") for ch in w)
    return re.sub(r"(.)\1+", r"\1", s)


def en_skeleton(word: str) -> str:
    w = word.lower().replace("'", "")
    for a, b in (("kh", "X"), ("sh", "#"), ("ch", "C"), ("gh", "G"), ("zh", "J"), ("ph", "F"), ("th", "T"), ("ck", "K")):
        w = w.replace(a, b)
    w = re.sub(r"(?<=[aeiou])h$", "", w)
    out = []
    for ch in w:
        if ch in "XCGJFT#K":
            out.append(ch)
        else:
            out.append({"b": "B", "p": "P", "t": "T", "s": "S", "j": "J", "h": "H", "d": "D", "z": "Z", "r": "R", "g": "G", "q": "K", "k": "K", "c": "K",
                        "f": "F", "l": "L", "m": "M", "n": "N", "x": "KS"}.get(ch, ""))
    return re.sub(r"(.)\1+", r"\1", "".join(out))


def _romanize(word: str) -> str:
    return "".join(_FA2LAT.get(ch, "") for ch in word.replace("‌", ""))


def _norm_en(word: str) -> str:
    w = word.lower().replace("'", "")
    for a, b in (("ee", "i"), ("oo", "u"), ("o", "u"), ("e", "i"), ("y", "i"), ("w", "u"), ("v", "u"), ("c", "k")):
        w = w.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", w)


class NameIndex:
    """Archive vocabulary grouped by consonant skeleton."""

    def __init__(self, vocab: Dict[str, int]):
        self.vocab = vocab
        self.by_sk: Dict[str, List[str]] = {}
        for w in vocab:
            sk = fa_skeleton(w)
            if len(sk) >= 2:
                self.by_sk.setdefault(sk, []).append(w)

    def lookup(self, name: str, k: int = 2) -> List[str]:
        from difflib import SequenceMatcher

        sk = en_skeleton(name)
        if len(sk) < 2:
            return []
        keys = {sk}
        if "q" in name.lower():  # q is written both ق and غ
            keys.add(sk.replace("K", "G"))
        if "g" in name.lower():
            keys.add(sk.replace("G", "K"))
        target = _norm_en(name)
        scored: List[Tuple[float, str]] = []
        for key in keys:
            for w in self.by_sk.get(key, []):
                sim = SequenceMatcher(None, target, _norm_en(_romanize(w))).ratio()
                scored.append((sim + 0.035 * math.log10(1 + self.vocab[w]), w))
        scored.sort(reverse=True)
        best = [w for s, w in scored if s >= 0.72]
        return best[:k]


def build_name_vocab(data_dir: Path, min_articles: int = 4) -> Path:
    """Words and how many archived articles use them -> data/rag/name_vocab.json"""
    import duckdb

    from anaram.analytics import _dedup_articles_sql

    rows = duckdb.connect().execute(
        f"""WITH t AS (SELECT unnest(list_distinct(string_split_regex(title_norm || ' ' || substr(body_norm,1,4000), '[^\\x{{0621}}-\\x{{064A}}\\x{{066E}}-\\x{{06D3}}\\x{{200c}}]+'))) AS w
              FROM ({_dedup_articles_sql(data_dir)}))
            SELECT w, count(*) n FROM t WHERE length(w) BETWEEN 2 AND 18 GROUP BY w HAVING n >= {int(min_articles)}"""
    ).fetchall()
    out = data_dir / "rag" / "name_vocab.json"
    out.write_text(json.dumps({w: int(n) for w, n in rows}, ensure_ascii=False), encoding="utf-8")
    return out


_INDEX_CACHE: Dict[str, Tuple[float, Optional[NameIndex]]] = {}


def get_name_index(data_dir: Path) -> Optional[NameIndex]:
    p = data_dir / "rag" / "name_vocab.json"
    if not p.exists():
        return None
    m = p.stat().st_mtime
    c = _INDEX_CACHE.get(str(p))
    if c is None or c[0] != m:
        _INDEX_CACHE[str(p)] = c = (m, NameIndex(json.loads(p.read_text(encoding="utf-8"))))
    return c[1]


@dataclass
class Translation:
    primary: List[str] = field(default_factory=list)   # one best Persian form per English word/phrase
    alternates: List[str] = field(default_factory=list)  # other forms
    unresolved: List[str] = field(default_factory=list)  # content words nothing matched
    content: List[Tuple[str, List[str]]] = field(default_factory=list)  # (english, persian forms)

    @property
    def text(self) -> str:
        return " ".join(dict.fromkeys(self.primary + self.alternates))


def translate(question: str, names: Optional[NameIndex], skip: Optional[Set[str]] = None) -> Translation:
    """Translate the English words of a question. Persian words, digits and `skip` words are ignored."""
    tr = Translation()
    q = question.replace("’", "'")
    low = q.lower()
    used = [False] * len(low)
    # In a sentence with capital letters, a name has one too: "expression" must not become the nearest-sounding Persian word
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", q)
    capitals = any(w[0].isupper() for w in words[1:])
    found: List[Tuple[int, str, List[str]]] = []
    for ph in _PHRASES:
        for m in re.finditer(rf"\b{re.escape(ph)}\b", low):
            if not any(used[m.start():m.end()]):
                used[m.start():m.end()] = [True] * (m.end() - m.start())
                found.append((m.start(), ph, LEXICON[ph]))
    for m in re.finditer(r"[A-Za-z][A-Za-z.'’-]*", q):
        if any(used[m.start():m.end()]):
            continue
        raw = m.group(0).strip(".'-")
        w = re.sub(r"'s$|'$", "", raw.lower())
        if not w or (skip and w in skip):
            continue
        # "WHO" the organisation vs "who" the question word
        if w in ("who", "us") and raw != w.upper():
            continue
        if w in LEXICON:
            found.append((m.start(), w, LEXICON[w]))
            continue
        if w in _IGNORE or (len(w) < 3):
            continue
        stem = next((s for s in (w.rstrip("s"), re.sub(r"(ing|ed)$", "", w), re.sub(r"(ing|ed)$", "e", w), re.sub(r"ies$", "y", w)) if s in LEXICON), None)
        if stem:
            found.append((m.start(), w, LEXICON[stem]))
            continue
        hits: List[str] = []
        if names and (raw[0].isupper() or not capitals):
            for part in (w.split("-") if "-" in w else [w]):
                if len(part) >= 3 and part not in _IGNORE:
                    hits += names.lookup(part)
        if hits:
            found.append((m.start(), w, hits))
        else:
            tr.unresolved.append(w)
    for _, en, fa in sorted(found):
        tr.content.append((en, fa))
        if fa[0] not in tr.primary:
            tr.primary.append(fa[0])
        tr.alternates += [x for x in fa[1:] if x not in tr.alternates]
    return tr
