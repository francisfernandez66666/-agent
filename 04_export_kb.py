#!/usr/bin/env python3
"""
04_export_kb.py — TM SQLite → 车机端多语资源文件
语向从 lib.ALL_LANGS 拿，保证与 01/02/lib 三处一致。
"""
import json
import re
import sqlite3
import unicodedata
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib import ALL_LANGS

DB_PATH = "data/tm.sqlite3"
OUT_DIR = Path("kb_export")


def make_key(zh: str, seen: dict) -> str:
    ascii_ish = re.sub(r"[^\w]+", "_", unicodedata.normalize("NFKD", zh)).strip("_").lower()
    key = ascii_ish[:40] if ascii_ish else "seg"
    if key in seen:
        seen[key] += 1
        key = f"{key}_{seen[key]}"
    else:
        seen[key] = 0
    return key


def main():
    conn = sqlite3.connect(DB_PATH)
    cols = ["zh", "module"] + ALL_LANGS
    rows = conn.execute(f"SELECT {','.join(cols)} FROM tm_segments ORDER BY id").fetchall()

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "by_lang").mkdir(exist_ok=True)
    (OUT_DIR / "by_module").mkdir(exist_ok=True)

    kb_all = {}
    by_lang = {lc: {} for lc in ALL_LANGS}
    by_module = {}
    seen_keys = {}

    for row in rows:
        d = dict(zip(cols, row))
        zh = d["zh"]
        key = make_key(zh, seen_keys)
        kb_all[zh] = {lc: d[lc] for lc in ALL_LANGS if d[lc]}

        for lc in ALL_LANGS:
            if d[lc]:
                by_lang[lc][key] = d[lc]

        modules = (d["module"] or "未分类").split(",")
        for m in modules:
            by_module.setdefault(m, {})[key] = {"zh": zh, **{lc: d[lc] for lc in ALL_LANGS if d[lc]}}

    with open(OUT_DIR / "kb_all.json", "w", encoding="utf-8") as f:
        json.dump(kb_all, f, ensure_ascii=False, indent=2)

    for lc, mapping in by_lang.items():
        with open(OUT_DIR / "by_lang" / f"{lc}.json", "w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)

    for m, mapping in by_module.items():
        safe_name = re.sub(r"[^\w\-]+", "_", m)[:60] or "未分类"
        with open(OUT_DIR / "by_module" / f"{safe_name}.json", "w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)

    print(f"导出完成：共 {len(kb_all)} 条词条")
    print(f"  {OUT_DIR/'kb_all.json'}")
    print(f"  {OUT_DIR/'by_lang'}/ 下 {len(by_lang)} 个语言文件")
    print(f"  {OUT_DIR/'by_module'}/ 下 {len(by_module)} 个模块文件")
    conn.close()


if __name__ == "__main__":
    main()