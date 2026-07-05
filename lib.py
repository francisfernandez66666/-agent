"""
scripts/lib.py — ROX 车机多语翻译知识库核心逻辑
被 scripts/01_build_tm.py、scripts/03_translate_new.py（命令行）
和 app.py / pages/02_设置.py（Streamlit）共用

模型名支持环境变量覆盖（不用改代码）：
  export CAR_KB_CHAT_MODEL="qwen2.5:7b"
  export CAR_KB_EMBED_MODEL="bge-m3"
不设置走下面默认值。
"""
import hashlib
import datetime
import json
import os
import re
import sqlite3
import numpy as np
import requests

# ==================== Ollama ====================
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"   # bge-m3 兼容旧端点
CHAT_MODEL = os.environ.get("CAR_KB_CHAT_MODEL", "qwen2.5:7b")
EMBED_MODEL = os.environ.get("CAR_KB_EMBED_MODEL", "bge-m3")   # typo EEMBED→EMBED 已修

# ==================== 语言定义（拆两份） ====================
TRANSLATE_LANGS = ["en", "ru", "ar", "es", "pt", "fr", "kk", "de", "zh_hant"]
ALL_LANGS = TRANSLATE_LANGS + ["ms", "id_lang", "th", "tr", "it", "pl", "sv"]

LANG_NAMES = {
    "en": "英语", "ru": "俄语", "ar": "阿拉伯语", "es": "西班牙语", "pt": "葡萄牙语",
    "fr": "法语", "kk": "哈萨克语", "de": "德语", "zh_hant": "繁体中文", "ms": "马来语",
    "id_lang": "印尼语", "th": "泰语", "tr": "土耳其语", "it": "意大利语",
    "pl": "波兰语", "sv": "瑞典语",
}

# ==================== 业务常量 ====================
HIGH_SIM = 0.96
FUZZY_SIM = 0.88
MED_SIM = 0.80
TOP_K = 4
TOP_FUZZY = 3  # ★ 模糊子串最多返几条候选

SYSTEM_PROMPT = """你是极石ROX车机UI文案的专业本地化翻译专家。
- 简洁、符合车机界面用语习惯（按钮、提示、告警），不啰嗦、不意译发挥。
- 保留原文占位符：%1$s、{0}、<xliff:g ...> 等，不翻译不删。
- 保留数字、单位、专有名词（ROX、TSP 等）不译。
- 若给"参考例句"，严格沿用其术语和风格，保持全车机术语统一。
- 只输出翻译结果，不加解释、不加引号。
"""

# ==================== 底层 ====================
DB_PATH = "data/tm.sqlite3"
EMB_PATH = "data/tm_embeddings.npz"


def get_db():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def ollama_is_up() -> bool:
    try:
        requests.get("http://localhost:11434/api/tags", timeout=2)
        return True
    except requests.exceptions.RequestException:
        return False


def embed(text: str) -> np.ndarray:
    text = str(text).strip()
    if not text:
        return np.zeros(1024, dtype=np.float32)
    r = requests.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL, "prompt": text}, timeout=60)
    r.raise_for_status()
    v = np.array(r.json()["embedding"], dtype=np.float32)
    return v / np.linalg.norm(v)


def load_index():
    if not os.path.exists(EMB_PATH):
        return np.array([]), np.array([])
    data = np.load(EMB_PATH)
    return data["ids"], data["vecs"]


def search(query_vec: np.ndarray, ids: np.ndarray, vecs: np.ndarray, k: int = TOP_K):
    if len(ids) == 0:
        return []
    sims = vecs @ query_vec
    order = np.argsort(-sims)[:k]
    return [(int(ids[i]), float(sims[i])) for i in order]


# ==================== 业务 ====================
def fetch_row(conn, rid: int) -> dict:
    cols = ["id", "zh", "module"] + ALL_LANGS
    r = conn.execute(f"SELECT {','.join(cols)} FROM tm_segments WHERE id=?", (rid,)).fetchone()
    return dict(zip(cols, r))


# ★ 改：返 list[dict]，按长度差升序，截 TOP_FUZZY
def fuzzy_substring_hits(conn, zh_short: str) -> list[dict]:
    """
    用户短句 zh_short 是 TM 某条长句的子串。
    返候选 list（每条是全量 ALL_LANGS dict），按 len(diff) 升序，最多 TOP_FUZZY 条。
    空则 []。
    """
    cur = conn.execute(
        "SELECT id, zh FROM tm_segments WHERE zh LIKE '%' || ? || '%'",
        (zh_short,),
    )
    rows = cur.fetchall()
    if not rows:
        return []

    # (diff, rid, long_zh)
    tagged = []
    for rid, long_zh in rows:
        diff = len(long_zh) - len(zh_short)
        if 0 <= diff <= 30:
            tagged.append((diff, rid, long_zh))

    # 按 diff 升序，取前 TOP_FUZZY
    tagged.sort(key=lambda x: x[0])
    return [fetch_row(conn, rid) for _, rid, _ in tagged[:TOP_FUZZY]]


def call_qwen(zh_text: str, examples: list[dict]) -> dict:
    example_block = ""
    if examples:
        example_block = "参考例句（沿用其术语和风格）：\n"
        for ex in examples:
            example_block += f"- 中文：{ex['zh']}\n"
            for lc in TRANSLATE_LANGS:
                if ex.get(lc):
                    example_block += f"  {LANG_NAMES[lc]}：{ex[lc]}\n"
        example_block += "\n"

    lang_list = "、".join(f"{code}={name}" for code, name in LANG_NAMES.items() if code in TRANSLATE_LANGS)
    user_prompt = f"""{example_block}请把下面这句车机中文文案翻译成以下语言，用 JSON 输出，key 用给定语言代码：
{lang_list}

中文原文：{zh_text}

只输出一个 JSON 对象，不要 markdown 代码块，不要多余文字。"""

    r = requests.post(OLLAMA_CHAT_URL, json={
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": "json",
    }, timeout=300)
    r.raise_for_status()
    content = r.json()["message"]["content"]
    content = re.sub(r"^```json|```$", "", content.strip(), flags=re.MULTILINE).strip()
    parsed = json.loads(content)

    return {lc: parsed.get(lc, "") for lc in TRANSLATE_LANGS}


def translate_one(conn, ids, vecs, zh_text: str) -> dict:
    """
    返回 {
      "mode": str,
      "matched_zh": str|None,
      "similarity": float,
      "translations": {lc:str},   # TRANSLATE_LANGS 9 语
      "candidates": list[dict]|None,  # ★ 新增：模糊多候选时挂 FULL 条（含 zh+module+ALL_LANGS）
    }
    """
    # 0. 精确
    exact = conn.execute("SELECT * FROM tm_segments WHERE zh=?", (zh_text,)).fetchone()
    if exact:
        cols = [d[0] for d in conn.execute("SELECT * FROM tm_segments LIMIT 1").description]
        row = dict(zip(cols, exact))
        return {
            "mode": "精确命中",
            "matched_zh": zh_text,
            "similarity": 1.0,
            "translations": {lc: row.get(lc, "") for lc in TRANSLATE_LANGS},
            "candidates": None,
        }

    # ★ 1. 模糊子串多候选
    fuzzies = fuzzy_substring_hits(conn, zh_text)
    if fuzzies:
        if len(fuzzies) == 1:
            pick = fuzzies[0]
            mode = "模糊子串-复用长句译文"
        else:
            # 多候选：默认取最长那条（语义最全，省 LLM token）
            pick = max(fuzzies, key=lambda r: len(r["zh"]))
            mode = f"模糊子串-多候选({len(fuzzies)})"

        return {
            "mode": mode,
            "matched_zh": pick["zh"],
            "similarity": 1.0,
            "translations": {lc: pick.get(lc, "") for lc in TRANSLATE_LANGS},
            "candidates": fuzzies,  # ★ 全量候选挂出去，前端以后可展示
        }

    # 2. 语义
    qvec = embed(zh_text)
    hits = search(qvec, ids, vecs, k=TOP_K)
    top_id, top_sim = hits[0] if hits else (None, 0.0)

    if top_id is not None and top_sim >= HIGH_SIM:
        row = fetch_row(conn, top_id)
        return {
            "mode": "语义高相似-直接复用",
            "matched_zh": row["zh"],
            "similarity": top_sim,
            "translations": {lc: row.get(lc, "") for lc in TRANSLATE_LANGS},
            "candidates": None,
        }

    # 3. 参考 / 全新
    examples = []
    if top_id is not None and top_sim >= MED_SIM:
        examples = [fetch_row(conn, rid) for rid, sim in hits if sim >= MED_SIM]
        mode = f"参考{len(examples)}条例句-本地模型生成"
    else:
        mode = "全新句子-本地模型生成"

    result = call_qwen(zh_text, examples)
    return {
        "mode": mode,
        "matched_zh": examples[0]["zh"] if examples else None,
        "similarity": top_sim,
        "translations": result,
        "candidates": None,
    }


def save_back(conn, zh_text: str, translations: dict, module: str | None = None):
    zh_hash = hashlib.md5(zh_text.encode("utf-8")).hexdigest()
    now = datetime.datetime.now().isoformat(timespec="seconds")

    cols = ["zh_hash", "zh"] + ALL_LANGS + ["updated_at"]
    vals = [zh_hash, zh_text] + [translations.get(lc, "") for lc in ALL_LANGS] + [now]
    if module:
        cols.append("module")
        vals.append(module)

    placeholders = ",".join(["?"] * len(cols))
    col_names = ",".join(f'"{c}"' for c in cols)
    conn.execute(
        f'INSERT INTO tm_segments ({col_names}) VALUES ({placeholders}) '
        f'ON CONFLICT(zh_hash) DO UPDATE SET '
        + ",".join(f'"{c}"=excluded."{c}"' for c in cols if c != "zh_hash"),
        vals,
    )
    conn.commit()


def tm_stats(conn) -> dict:
    total = conn.execute("SELECT COUNT(*) FROM tm_segments").fetchone()[0]
    per_lang = {}
    for lc in ALL_LANGS:
        per_lang[lc] = conn.execute(f'SELECT COUNT(*) FROM tm_segments WHERE "{lc}" IS NOT NULL').fetchone()[0]
    return {"total": total, "per_lang": per_lang}