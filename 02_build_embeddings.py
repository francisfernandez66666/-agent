#!/usr/bin/env python3
"""
02_build_embeddings.py — TM 全量中文 → 向量 npz（供语义检索）
embed 统一走 lib.embed()，模型名自动继承 lib.EMBED_MODEL（bge-m3 / env 覆盖），
不再本地重写一份。
"""
import sys
from pathlib import Path

import sqlite3
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib import embed, load_index   # load_index 读 npz 是 lib 的事，但 02 是写 npz，不冲突

DB_PATH = "data/tm.sqlite3"
OUT_PATH = "data/tm_embeddings.npz"


def main():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT id, zh FROM tm_segments ORDER BY id").fetchall()
    ids, vecs = [], []
    print(f"共 {len(rows)} 条待向量化，用 {embed.__globals__['EMBED_MODEL']}（lib 口径）...")

    for i, (rid, zh) in enumerate(rows):
        vec = embed(zh)          # ← 直接调 lib.embed，模型/超时/Ollama 地址全在 lib 里管
        vecs.append(vec)
        ids.append(rid)
        if (i + 1) % 200 == 0 or (i + 1) == len(rows):
            print(f"  已完成 {i + 1}/{len(rows)}")

    vecs = np.array(vecs, dtype=np.float32)
    # 预归一化，检索时点积 = cosine
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    np.savez(OUT_PATH, ids=np.array(ids), vecs=vecs)
    print(f"向量索引已保存：{OUT_PATH}（{vecs.shape[0]} 条，维度 {vecs.shape[1]}）")
    conn.close()


if __name__ == "__main__":
    main()