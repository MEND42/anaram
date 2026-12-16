from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from anaram.agent_tools import execute_agent_tool, plan_agent_tools
from anaram.config import DEFAULT_DATA_DIR
from anaram.graph import check_afghan_dari_dialect

logger = logging.getLogger(__name__)


def eval_dir(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    d = data_dir / "eval"
    d.mkdir(parents=True, exist_ok=True)
    return d


def generate_100_question_eval_set(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Build a reproducible 100-question Afghan Persian & English benchmark with expected tools & args."""
    cases: List[Dict[str, Any]] = []

    def add(qid: str, lang: str, question: str, expected_tool: str, expected_args: Optional[Dict[str, Any]] = None) -> None:
        cases.append(
            {
                "id": qid,
                "lang": lang,
                "question": question,
                "expected_tool": expected_tool,
                "expected_args": expected_args or {},
            }
        )

    # 1. 18 timeline questions (EN + FA)
    timeline_pairs = [
        ("en", "How has coverage of drought changed over time?", {"term": "خشکسالی"}),
        ("en", "Show the timeline of girls' education from 2014 to 2026", {"term": "تحصیل دختران"}),
        ("en", "Trend of university coverage in Herat", {"term": "پوهنتون", "province": "Herat"}),
        ("en", "Timeline of economy coverage in Etilaatroz", {"term": "اقتصاد", "outlet": "etilaatroz"}),
        ("en", "How has refugee coverage shifted over time?", {"term": "مهاجرین"}),
        ("en", "Show yearly trend chart for explosions", {"term": "انفجار"}),
        ("en", "Timeline of peace talks from 2014 to 2026", {"term": "صلح"}),
        ("en", "How has humanitarian aid coverage changed over time?", {"term": "بشردوستانه"}),
        ("en", "Trend of earthquake reports in Afghanistan", {"term": "زلزله"}),
        ("fa", "روند گزارش‌های «پوهنتون» از ۲۰۱۴ تا ۲۰۲۶ را با نمودار نشان بده", {"term": "پوهنتون"}),
        ("fa", "تغییر پوشش خشکسالی در طول زمان چگونه بوده است؟", {"term": "خشکسالی"}),
        ("fa", "نمودار سالانه گزارش‌های اقتصاد را نشان بده", {"term": "اقتصاد"}),
        ("fa", "روند پوشش زنان در رسانه اطلاعات روز چطور بوده است؟", {"term": "زنان", "outlet": "etilaatroz"}),
        ("fa", "آمار و روند گزارش‌های مهاجرین از ۲۰۱۴ تا ۲۰۲۶", {"term": "مهاجرین"}),
        ("fa", "روند گزارش‌های زلزله در ولایت هرات را نشان بده", {"term": "زلزله", "province": "Herat"}),
        ("fa", "تغییرات سالانه پوشش مکاتب دخترانه چگونه بوده است؟", {"term": "مکاتب"}),
        ("fa", "روند گزارش‌های صلح در طلوع‌نیوز چگونه تغییر کرد؟", {"term": "صلح", "outlet": "tolonews_dari"}),
        ("fa", "نمودار تعداد گزارش‌های صحت از ۲۰۱۴ تا ۲۰۲۶", {"term": "صحت"}),
    ]
    for i, (lang, q, args) in enumerate(timeline_pairs, 1):
        add(f"tl_{i:02d}", lang, q, "timeline", args)

    # 2. 18 compare questions (outlet vs outlet, era vs era, province vs province)
    compare_pairs = [
        ("en", "How did TOLOnews and Etilaatroz cover girls' education before and after 2021?", {"by": "outlet"}),
        ("en", "Compare framing between Etilaatroz and BBC Persian", {"by": "outlet"}),
        ("en", "Compare Hasht-e Subh and Pajhwok on economy", {"by": "outlet", "term": "اقتصاد"}),
        ("en", "Compare Radio Azadi and Afghanistan International on women", {"by": "outlet", "term": "زنان"}),
        ("en", "Compare Kabul and Herat coverage of drought", {"by": "province", "term": "خشکسالی"}),
        ("en", "Compare Bamyan and Kandahar media coverage", {"by": "province"}),
        ("en", "Compare Balkh and Nangarhar coverage of economy", {"by": "province", "term": "اقتصاد"}),
        ("en", "Compare coverage of schools before and after 2021", {"by": "era", "term": "مکاتب"}),
        ("en", "Compare coverage of peace before and after 2021", {"by": "era", "term": "صلح"}),
        ("fa", "تفاوت پوشش طلوع‌نیوز و اطلاعات روز درباره تحصیل دختران چیست؟", {"by": "outlet", "term": "تحصیل دختران"}),
        ("fa", "اطلاعات روز و بی‌بی‌سی را در پوشش اقتصاد مقایسه کن", {"by": "outlet", "term": "اقتصاد"}),
        ("fa", "مقایسه پوشش هشت صبح و پژواک درباره مهاجرین", {"by": "outlet", "term": "مهاجرین"}),
        ("fa", "پوشش رسانه‌ای کابل و هرات را مقایسه کن", {"by": "province"}),
        ("fa", "تفاوت پوشش بامیان و بلخ در گزارش‌های رسانه‌ها چیست؟", {"by": "province"}),
        ("fa", "پوشش پوهنتون را پیش و پس از ۲۰۲۱ مقایسه کن", {"by": "era", "term": "پوهنتون"}),
        ("fa", "مقایسه پوشش خشکسالی پیش و پس از اگست ۲۰۲۱", {"by": "era", "term": "خشکسالی"}),
        ("fa", "مقایسه پوشش خبرنگاران پیش و پس از ۲۰۲۱", {"by": "era", "term": "خبرنگاران"}),
        ("fa", "تفاوت پوشش رادیو آزادی و افغانستان اینترنشنال در موضوع زنان", {"by": "outlet", "term": "زنان"}),
    ]
    for i, (lang, q, args) in enumerate(compare_pairs, 1):
        add(f"cmp_{i:02d}", lang, q, "compare", args)

    # 3. 20 top() questions (provinces, entities, topics, terms, events)
    top_pairs = [
        ("en", "Which provinces got more coverage of drought?", {"what": "provinces", "term": "خشکسالی"}),
        ("en", "Which provinces got the highest share of earthquake coverage?", {"what": "provinces", "term": "زلزله"}),
        ("en", "What are the top covered provinces across Afghanistan?", {"what": "provinces"}),
        ("en", "Which provinces had more coverage of universities?", {"what": "provinces", "term": "پوهنتون"}),
        ("fa", "کدام ولایت‌ها بیشترین پوشش خشکسالی را داشته‌اند؟", {"what": "provinces", "term": "خشکسالی"}),
        ("fa", "پرخبرترین ولایت‌های افغانستان کدام‌اند؟", {"what": "provinces"}),
        ("en", "Who is mentioned with طالبان and how has that changed since 2021?", {"what": "entities", "entity": "طالبان"}),
        ("en", "Who is mentioned most with Ashraf Ghani?", {"what": "entities", "entity": "اشرف غنی"}),
        ("en", "Who is mentioned with United Nations in the archive?", {"what": "entities", "entity": "سازمان ملل متحد"}),
        ("en", "Which entities rose most after 2021?", {"what": "entities"}),
        ("fa", "اشرف غنی بیشتر با چه کسانی هم‌رخدادی داشته است؟", {"what": "entities", "entity": "اشرف غنی"}),
        ("fa", "نهادهای مرتبط با سازمان ملل متحد کدام‌اند؟", {"what": "entities", "entity": "سازمان ملل متحد"}),
        ("en", "What are the top 5 topics across all articles?", {"what": "topics"}),
        ("en", "Show the main discovered themes in the archive", {"what": "topics"}),
        ("fa", "پنج موضوع برتر رسانه‌های افغانستان کدام‌اند؟", {"what": "topics"}),
        ("fa", "موضوعات اصلی کل آرشیف را دسته‌بندی کن", {"what": "topics"}),
        ("en", "Which words rose or fell most since 2021?", {"what": "terms"}),
        ("fa", "کدام واژگان پس از ۲۰۲۱ کلیدواژگی بیشتری داشته‌اند؟", {"what": "terms"}),
        ("en", "Which cross-outlet events had the widest coverage?", {"what": "events"}),
        ("fa", "رویدادهای مشترک رسانه‌ها که بیشترین پوشش را داشتند کدام‌اند؟", {"what": "events"}),
    ]
    for i, (lang, q, args) in enumerate(top_pairs, 1):
        add(f"top_{i:02d}", lang, q, "top", args)

    # 4. 14 explain_spike() questions
    spike_pairs = [
        ("en", "Why did coverage of universities spike in 2022?", {"term": "پوهنتون", "period": "2022"}),
        ("en", "Explain why coverage of drought peaked in 2021", {"term": "خشکسالی", "period": "2021"}),
        ("en", "Why did earthquake coverage spike in 2023?", {"term": "زلزله", "period": "2023"}),
        ("en", "Explain why refugee coverage spiked in 2023", {"term": "مهاجرین", "period": "2023"}),
        ("en", "Why did girls' education coverage peak?", {"term": "تحصیل دختران"}),
        ("en", "Explain the spike in explosion reports in 2018", {"term": "انفجار", "period": "2018"}),
        ("en", "Why did peace talks coverage spike in 2020?", {"term": "صلح", "period": "2020"}),
        ("fa", "چرا پوشش پوهنتون در سال 2022 جهش داشت؟", {"term": "پوهنتون", "period": "2022"}),
        ("fa", "دلیل افزایش و اوج گزارش‌های زلزله در سال 2023 چیست؟", {"term": "زلزله", "period": "2023"}),
        ("fa", "چرا گزارش‌های مهاجرین در سال 2023 اوج گرفت؟", {"term": "مهاجرین", "period": "2023"}),
        ("fa", "علت جهش گزارش‌های خشکسالی چه بوده است؟", {"term": "خشکسالی"}),
        ("fa", "چرا پوشش انتخابات در سال 2019 اوج داشت؟", {"term": "انتخابات", "period": "2019"}),
        ("fa", "دلیل جهش پوشش زنان در سال 2022 کدام گزارش‌ها بودند؟", {"term": "زنان", "period": "2022"}),
        ("fa", "چرا پوشش سیلاب در سال 2024 اوج گرفت؟", {"term": "سیلاب", "period": "2024"}),
    ]
    for i, (lang, q, args) in enumerate(spike_pairs, 1):
        add(f"spk_{i:02d}", lang, q, "explain_spike", args)

    # 5. 12 summarize() questions
    sum_pairs = [
        ("en", "Policy brief on Bamyan coverage", {"scope": "province", "province": "Bamyan"}),
        ("en", "Summarize media coverage of Herat", {"scope": "province", "province": "Herat"}),
        ("en", "Brief on Kandahar 2014 to 2026", {"scope": "province", "province": "Kandahar"}),
        ("en", "Summary of Balkh coverage", {"scope": "province", "province": "Balkh"}),
        ("en", "Policy brief on Panjshir", {"scope": "province", "province": "Panjshir"}),
        ("en", "Summarize media coverage in Nangarhar", {"scope": "province", "province": "Nangarhar"}),
        ("fa", "خلاصه تحلیلی ولایت بامیان را بده", {"scope": "province", "province": "Bamyan"}),
        ("fa", "یادداشت سیاستی درباره ولایت هرات بنویس", {"scope": "province", "province": "Herat"}),
        ("fa", "خلاصه پوشش رسانه‌ای ولایت غزنی", {"scope": "province", "province": "Ghazni"}),
        ("fa", "خلاصه پوشش رسانه‌ای ولایت بدخشان", {"scope": "province", "province": "Badakhshan"}),
        ("fa", "گزارش جامع ولایت کندهار", {"scope": "province", "province": "Kandahar"}),
        ("fa", "خلاصه پوشش رسانه‌ای ولایت پنجشیر", {"scope": "province", "province": "Panjshir"}),
    ]
    for i, (lang, q, args) in enumerate(sum_pairs, 1):
        add(f"sum_{i:02d}", lang, q, "summarize", args)

    # 6. 8 lexicon() questions
    lex_pairs = [
        ("en", "Analyze Afghan Persian vocabulary across all 7 outlets", {}),
        ("en", "How frequently are Pashto loanwords used across outlets?", {}),
        ("en", "Check vocabulary authenticity in BBC Persian", {"outlet": "bbc_dari"}),
        ("en", "Analyze lexicon shift in Pajhwok News", {"outlet": "pajhwok_dari"}),
        ("fa", "اصالت واژگانی فارسی افغانستان در هفت رسانه چگونه است؟", {}),
        ("fa", "میزان استفاده از وام‌واژه‌های پشتو در رسانه‌ها چقدر است؟", {}),
        ("fa", "واژگان فارسی افغانستان در بی‌بی‌سی چگونه است؟", {"outlet": "bbc_dari"}),
        ("fa", "واژگان فارسی افغانستان در طلوع‌نیوز را بررسی کن", {"outlet": "tolonews_dari"}),
    ]
    for i, (lang, q, args) in enumerate(lex_pairs, 1):
        add(f"lex_{i:02d}", lang, q, "lexicon", args)

    # 7. 10 find_articles (Hybrid RAG) questions — must NOT force an analytics chart
    rag_pairs = [
        ("en", "What did residents say about water shortages near the Helmand river?", {}),
        ("en", "Find earlier coverage of the Kamal Khan Dam opening ceremony.", {}),
        ("en", "What happened when Kabul University libraries were renovated?", {}),
        ("en", "How did local shopkeepers react to Afghani banknote shortages?", {}),
        ("en", "Find reports about cultural heritage preservation in Bamyan Buddhas.", {}),
        ("fa", "گزارش رسانه‌ها درباره وضعیت بانکنوت‌های افغانی در سرای شهزاده چیست؟", {}),
        ("fa", "در مورد بازداشت خبرنگاران محلی چه گزارش‌هایی منتشر شده است؟", {}),
        ("fa", "واکنش دهاقین به کاهش بارندگی و خشکی کاریزها چه بوده است؟", {}),
        ("fa", "جزئیات افتتاح سرک حلقوی در غرب کشور چگونه گزارش شده است؟", {}),
        ("fa", "وضعیت کتابخانه‌های عامه و مطالعه جوانان چگونه روایت شده است؟", {}),
    ]
    for i, (lang, q, args) in enumerate(rag_pairs, 1):
        add(f"rag_{i:02d}", lang, q, "find_articles", args)

    assert len(cases) == 100, f"Expected 100 eval questions, got {len(cases)}"
    out_path = eval_dir(data_dir) / "anaram_eval_100.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    return out_path


def run_eval_suite(
    data_dir: Path = DEFAULT_DATA_DIR,
    model_label: str = "anaram-router-baseline",
    execute_tools_sample: int = 20,
) -> Dict[str, Any]:
    """Run the 100-question evaluation suite measuring tool routing accuracy, argument match, execution & dialect purity."""
    eval_path = eval_dir(data_dir) / "anaram_eval_100.jsonl"
    if not eval_path.exists():
        generate_100_question_eval_set(data_dir=data_dir)

    cases = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    tool_correct = 0
    arg_checks_total = 0
    arg_checks_passed = 0
    by_tool: Dict[str, Dict[str, int]] = {}
    failures: List[Dict[str, Any]] = []

    exec_passed = 0
    exec_total = 0
    dialect_clean = 0

    for idx, c in enumerate(cases):
        exp_tool = c["expected_tool"]
        by_tool.setdefault(exp_tool, {"total": 0, "correct": 0})
        by_tool[exp_tool]["total"] += 1

        planned = plan_agent_tools(c["question"])
        got_tool = planned[0][0] if planned else "find_articles"
        got_args = planned[0][1] if planned else {}

        if got_tool == exp_tool:
            tool_correct += 1
            by_tool[exp_tool]["correct"] += 1
            for k, v in (c.get("expected_args") or {}).items():
                arg_checks_total += 1
                if str(got_args.get(k, "")).lower() == str(v).lower():
                    arg_checks_passed += 1
        else:
            failures.append(
                {
                    "id": c["id"],
                    "question": c["question"],
                    "expected": exp_tool,
                    "got": got_tool,
                    "got_args": got_args,
                }
            )

        # Execute a stratified sample end-to-end against DuckDB & check Afghan Persian purity
        if idx % max(1, len(cases) // max(1, execute_tools_sample)) == 0 and got_tool != "find_articles":
            exec_total += 1
            try:
                out = execute_agent_tool(got_tool, got_args, data_dir=data_dir)
                if out.get("summary_fa"):
                    exec_passed += 1
                    if not check_afghan_dari_dialect(out["summary_fa"]):
                        dialect_clean += 1
            except Exception as exc:
                logger.warning("Eval execution failed for %s: %s", c["id"], exc)

    report = {
        "model_label": model_label,
        "evaluated_at": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "total_questions": len(cases),
        "tool_routing_accuracy_pct": round(100.0 * tool_correct / max(1, len(cases)), 1),
        "argument_accuracy_pct": round(100.0 * arg_checks_passed / max(1, arg_checks_total), 1) if arg_checks_total else 100.0,
        "end_to_end_exec_pass_pct": round(100.0 * exec_passed / max(1, exec_total), 1) if exec_total else 100.0,
        "afghan_persian_dialect_purity_pct": round(100.0 * dialect_clean / max(1, exec_passed), 1) if exec_passed else 100.0,
        "per_tool_breakdown": {
            t: {
                "total": v["total"],
                "correct": v["correct"],
                "accuracy_pct": round(100.0 * v["correct"] / max(1, v["total"]), 1),
            }
            for t, v in by_tool.items()
        },
        "sample_failures": failures[:10],
    }

    (eval_dir(data_dir) / "latest_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def load_latest_eval_report(data_dir: Path = DEFAULT_DATA_DIR) -> Optional[Dict[str, Any]]:
    p = eval_dir(data_dir) / "latest_eval_report.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
