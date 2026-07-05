"""
pages/02_settings.py — ROX 翻译 Agent · 设置页
传统多页面模式：sidebar 自动有「app」可回
点击按钮 rerun 自然停留在当前页，无需手动固页
"""
import io
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import lib  # noqa: E402

st.set_page_config(page_title="ROX 翻译 Agent · 设置", layout="wide")

st.title("⚙️ 更多功能 · 设置")
st.caption("极石 ROX 车机多语言翻译知识库 · 批量翻译 / 检索 / 导入重建导出")

# ==================== session_state 初始化 ====================
if "setting_mode" not in st.session_state:
    st.session_state.setting_mode = "批量翻译"
if "batch_df" not in st.session_state:
    st.session_state.batch_df = None
if "search_q" not in st.session_state:
    st.session_state.search_q = ""
if "search_rows" not in st.session_state:
    st.session_state.search_rows = []

@st.cache_resource
def get_conn():
    return lib.get_db()

def run_script(script_name: str) -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script_name)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    return result.returncode == 0, result.stdout + result.stderr

conn = get_conn()

# ==================== 三块 ====================
mode = st.radio(
    "设置项", ["批量翻译", "知识库检索", "导入/重建/导出"],
    horizontal=True, label_visibility="collapsed",
    key="setting_mode_radio",
)
st.session_state.setting_mode = mode

# —— 1. 批量翻译（TRANSLATE_LANGS 9 语）——
if mode == "批量翻译":
    st.markdown("#### 批量翻译")
    st.caption("每行一句中文，或上传 txt")
    batch_text = st.text_area(
        "批量输入", height=120,
        placeholder="请检查轮胎胎压\n车门未关闭\n座椅加热已开启",
    )
    uploaded = st.file_uploader("或上传 txt", type=["txt"])

    if st.button("开始批量翻译", key="batch_tr", type="primary"):
        lines = []
        if uploaded:
            lines = io.TextIOWrapper(uploaded, encoding="utf-8").read().splitlines()
        elif batch_text.strip():
            lines = batch_text.strip().splitlines()
        lines = [l.strip() for l in lines if l.strip()]

        if not lines:
            st.warning("没有可翻译的内容")
        elif not lib.ollama_is_up():
            st.error("Ollama 没启")
        else:
            ids, vecs = lib.load_index()
            rows = []
            prog = st.progress(0.0, text="翻译中...")
            for i, zh in enumerate(lines):
                r = lib.translate_one(conn, ids, vecs, zh)
                lib.save_back(conn, zh, r["translations"])
                rows.append({
                    "中文": zh, "模式": r["mode"], "相似度": round(r["similarity"], 3),
                    **{lib.LANG_NAMES[lc]: r["translations"].get(lc) for lc in lib.TRANSLATE_LANGS},
                })
                prog.progress((i + 1) / len(lines), text=f"{i+1}/{len(lines)}")
            df = pd.DataFrame(rows)
            st.session_state.batch_df = df
            st.success(f"完成 {len(lines)} 条，已写回")
            st.dataframe(df, use_container_width=True)
            c1, c2 = st.columns(2)
            c1.download_button(
                "JSON", df.to_json(orient="records", force_ascii=False, indent=2),
                "batch.json", "application/json",
            )
            c2.download_button(
                "CSV", df.to_csv(index=False).encode("utf-8-sig"),
                "batch.csv", "text/csv",
            )
    elif st.session_state.batch_df is not None:
        st.dataframe(st.session_state.batch_df, use_container_width=True)
        c1, c2 = st.columns(2)
        c1.download_button(
            "JSON", st.session_state.batch_df.to_json(orient="records", force_ascii=False, indent=2),
            "batch.json", "application/json",
        )
        c2.download_button(
            "CSV", st.session_state.batch_df.to_csv(index=False).encode("utf-8-sig"),
            "batch.csv", "text/csv",
        )

# —— 2. 知识库检索（ALL_LANGS 16 语）——
elif mode == "知识库检索":
    st.markdown("#### 知识库检索")
    q = st.text_input(
        "中文关键字模糊搜",
        value=st.session_state.search_q,
        key="search_q_input",
    )
    if st.button("检索", key="search_btn") or q.strip():
        st.session_state.search_q = q.strip()
        if q.strip():
            cols = ["zh", "module"] + lib.ALL_LANGS
            rows = conn.execute(
                f"SELECT {','.join(cols)} FROM tm_segments WHERE zh LIKE ? LIMIT 200",
                (f"%{q.strip()}%",),
            ).fetchall()
            st.session_state.search_rows = rows
            if rows:
                df = pd.DataFrame(
                    rows,
                    columns=["中文", "模块"] + [lib.LANG_NAMES[lc] for lc in lib.ALL_LANGS],
                )
                st.caption(f"{len(rows)} 条")
                st.dataframe(df, use_container_width=True)
            else:
                st.info("无匹配")
        else:
            st.session_state.search_rows = []
    elif st.session_state.search_rows:
        df = pd.DataFrame(
            st.session_state.search_rows,
            columns=["中文", "模块"] + [lib.LANG_NAMES[lc] for lc in lib.ALL_LANGS],
        )
        st.caption(f"{len(st.session_state.search_rows)} 条")
        st.dataframe(df, use_container_width=True)

# —— 3. 导入/重建/导出 ——
elif mode == "导入/重建/导出":
    st.markdown("#### 导入新的翻译 Excel")
    xlsx_files = st.file_uploader(
        "可一次选多个 xlsx", type=["xlsx"], accept_multiple_files=True
    )
    if st.button("导入并合并到知识库", key="import_xlsx"):
        if not xlsx_files:
            st.warning("请先选择文件")
        else:
            tmp = ROOT / "data" / "_uploads"
            tmp.mkdir(parents=True, exist_ok=True)
            paths = []
            for f in xlsx_files:
                p = tmp / f.name
                p.write_bytes(f.getvalue())
                paths.append(str(p))
            with st.spinner("导入中..."):
                r = subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / "01_build_tm.py"), *paths],
                    capture_output=True, text=True, cwd=str(ROOT),
                )
            st.code(r.stdout + r.stderr)
            if r.returncode == 0:
                st.success("导入完成，建议接下来点「重建向量索引」")
                conn.close()

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 重建向量索引", key="rebuild_idx"):
            with st.spinner("embedding 中..."):
                ok, log = run_script("02_build_embeddings.py")
            st.code(log)
            if ok:
                (ROOT / "data" / ".index_stamp").touch()
                st.success("索引已重建，返回聊天页刷新即可")
    with c2:
        if st.button("📦 导出车机端多语言 JSON", key="export_kb"):
            with st.spinner("导出中..."):
                ok, log = run_script("04_export_kb.py")
            st.code(log)
            if ok:
                st.success("→ kb_export/")
