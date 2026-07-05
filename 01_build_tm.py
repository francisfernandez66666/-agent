#!/usr/bin/env python3
"""
01_build_tm.py
将「已翻译好的多语言 Excel」清洗、去重、合并，构建成结构化的翻译记忆库 (Translation Memory)。
输出：
  - data/tm.sqlite3   结构化数据库，后续所有脚本都基于它
  - data/tm_export.csv 人工可读的合并结果，方便你抽查质量

用法：
  python 01_build_tm.py /path/to/your.xlsx [/path/to/another.xlsx ...]

支持一次传入多个 excel 文件，会自动合并去重（增量导入新的翻译文件时也用这个脚本）。
"""
import sys
import sqlite3
import hashlib
import datetime
import pandas as pd

# 中文表头 -> 内部短代码 的映射。以后你新增语种，只需要在这里加一行。
COLUMN_MAP = {
    "模块": "module",
    "中文文案": "zh",
    "中文缩改": "zh_short",
    "翻译填写-英语": "en",
    "翻译填写-俄语": "ru",
    "翻译填写-阿拉伯语": "ar",
    "翻译填写-西班牙语": "es",
    "翻译填写-葡萄牙语": "pt",
    "翻译填写-法语": "fr",
    "翻译填写-哈萨克语": "kk",
    "翻译填写-德语": "de",
    "翻译填写-繁体中文": "zh_hant",
    "翻译填写-马来语": "ms",
    "翻译填写-印尼语": "id_lang",
    "翻译填写-泰语": "th",
    "翻译填写-土耳其语": "tr",
    "翻译填写-意大利语": "it",
    "翻译填写-波兰语": "pl",
    "翻译填写-瑞典": "sv",
}

LANG_COLS = [v for k, v in COLUMN_MAP.items() if v not in ("module", "zh", "zh_short")]

DB_PATH = "data/tm.sqlite3"
CSV_PATH = "data/tm_export.csv"


def load_one(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})
    keep = ["module", "zh", "zh_short"] + [c for c in LANG_COLS if c in df.columns]
    df = df[[c for c in keep if c in df.columns]]
    # 丢掉中文原文为空的行（多是表格里的空行/说明行）
    df = df[df["zh"].notna() & (df["zh"].astype(str).str.strip() != "")]
    for c in df.columns:
        df[c] = df[c].astype(object).apply(lambda x: str(x).strip() if pd.notna(x) else None)
    df["source_file"] = path
    return df


def merge_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """同一句中文可能在表里出现多次（不同模块），把各语种翻译取第一个非空值合并成一行，
    同时保留 module 作为逗号分隔的多值字段，方便你知道这句话用在哪些场景。"""

    def agg(group: pd.DataFrame) -> pd.Series:
        out = {}
        for col in ["zh_short"] + LANG_COLS:
            vals = [v for v in group.get(col, pd.Series(dtype=object)) if pd.notna(v) and str(v).strip()]
            out[col] = vals[0] if vals else None
        modules = sorted(set(str(m) for m in group["module"] if pd.notna(m) and str(m).strip()))
        out["module"] = ",".join(modules) if modules else None
        return pd.Series(out)

    merged = df.groupby("zh", as_index=False).apply(agg, include_groups=False)
    if "zh" not in merged.columns:
        merged.insert(0, "zh", df.groupby("zh").size().index)
    return merged.reset_index(drop=True)


def build(paths: list[str]):
    frames = [load_one(p) for p in paths]
    all_df = pd.concat(frames, ignore_index=True)
    merged = merge_duplicates(all_df)

    now = datetime.datetime.now().isoformat(timespec="seconds")
    merged["updated_at"] = now
    merged["zh_hash"] = merged["zh"].apply(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest())

    conn = sqlite3.connect(DB_PATH)
    cols = ["zh_hash", "zh", "zh_short", "module"] + LANG_COLS + ["updated_at"]
    create_cols_sql = ",\n  ".join([f'"{c}" TEXT' for c in cols])
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS tm_segments (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          {create_cols_sql},
          UNIQUE(zh_hash)
        )
    """)
    placeholders = ",".join(["?"] * len(cols))
    col_names = ",".join([f'"{c}"' for c in cols])
    rows = [tuple(r[c] for c in cols) for _, r in merged.iterrows()]
    conn.executemany(
        f"INSERT INTO tm_segments ({col_names}) VALUES ({placeholders}) "
        f"ON CONFLICT(zh_hash) DO UPDATE SET "
        + ",".join([f'"{c}"=excluded."{c}"' for c in cols if c != "zh_hash"]),
        rows,
    )
    conn.commit()

    total = conn.execute("SELECT COUNT(*) FROM tm_segments").fetchone()[0]
    print(f"TM 数据库已更新：{DB_PATH}，当前共 {total} 条不重复中文片段。")

    export_cols = ["zh", "zh_short", "module"] + LANG_COLS + ["updated_at"]
    full = pd.read_sql(f"SELECT {','.join(export_cols)} FROM tm_segments", conn)
    full.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"人工可读版本已导出：{CSV_PATH}")
    conn.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    build(sys.argv[1:])
