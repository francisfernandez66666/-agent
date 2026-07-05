#!/usr/bin/env python3
"""
03_translate_new.py — 命令行单句/批量翻译（与 app.py 共用 lib.translate_one）
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", help="单句中文文案")
    ap.add_argument("--file", help="批量文件，每行一句中文文案")
    ap.add_argument("--out", default="data/new_translations.json", help="批量结果输出路径")
    args = ap.parse_args()

    if not lib.ollama_is_up():
        print("连不上本地 Ollama（http://localhost:11434），先 ollama serve 或跑 start_model.command")
        return

    conn = lib.get_db()
    ids, vecs = lib.load_index()
    if len(ids) == 0:
        print("⚠️ 向量索引为空（data/tm_embeddings.npz 不存在），语义检索退化成精确/LIKE。"
              "先跑：python scripts/01_build_tm.py <xlsx> 再 python scripts/02_build_embeddings.py")

    texts = []
    if args.text:
        texts = [args.text]
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
    else:
        print(__doc__)
        return

    all_results = {}
    for zh_text in texts:
        result = lib.translate_one(conn, ids, vecs, zh_text)
        mode = result["mode"]
        sim = result["similarity"]
        print(f"[{mode}] sim={sim:.3f} 「{zh_text}」→ 匹配：「{result.get('matched_zh')}」")
        lib.save_back(conn, zh_text, result["translations"])
        all_results[zh_text] = result["translations"]
        print(json.dumps(result["translations"], ensure_ascii=False, indent=2))
        print("-" * 40)

    if args.file:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"批量结果已保存：{args.out}")
        print("提醒：新句子已写回 data/tm.sqlite3，请再跑一次 02_build_embeddings.py 让新句进索引。")


if __name__ == "__main__":
    main()