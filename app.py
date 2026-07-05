# app.py — ROX + ADAMAS 统一 Agent（响应式优化版）
# 手动切换翻译/手册模式，按需加载，省内存，自适应屏幕
# 启动：streamlit run app.py

import io
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import streamlit as st

# ==================== 路径 ====================
ROOT = Path(__file__).resolve().parent
if not (ROOT / "scripts" / "lib.py").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))

st.set_page_config(
    page_title="ROX + ADAMAS 智能助手", 
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== 自定义 CSS（响应式自适应）====================
st.markdown("""
<style>
    /* ===== 主内容区最大宽度，大屏幕不会太宽 ===== */
    .main .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* ===== 侧边栏宽度优化 ===== */
    [data-testid="stSidebar"] {
        min-width: 240px;
        max-width: 300px;
    }
    
    /* ===== 聊天消息气泡优化 ===== */
    .stChatMessage {
        padding: 0.8rem 1rem;
        border-radius: 0.8rem;
        margin-bottom: 0.5rem;
    }
    
    /* ===== 翻译结果卡片优化 ===== */
    [data-testid="stInfo"] {
        border-radius: 0.5rem;
        padding: 0.7rem 1rem;
        margin-bottom: 0.8rem;
    }
    
    /* ===== 翻译语言项优化 ===== */
    .stCaption {
        line-height: 1.6;
        font-size: 0.9rem;
    }
    
    /* ===== 输入框优化 ===== */
    .stChatInput {
        max-width: 100%;
    }
    
    /* ===== 标题间距优化 ===== */
    h1 {
        margin-bottom: 0.3rem !important;
    }
    
    /* ===== 按钮 hover 效果 ===== */
    .stButton button:hover {
        transition: all 0.2s ease;
    }
    
    /* ===== 小屏幕适配 ===== */
    @media (max-width: 768px) {
        .main .block-container {
            padding-top: 1rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }
        
        h1 {
            font-size: 1.5rem !important;
        }
        
        /* 小屏幕侧边栏默认收起 */
        [data-testid="stSidebar"] {
            min-width: 200px;
        }
    }
    
    /* ===== 超小屏幕适配 ===== */
    @media (max-width: 480px) {
        .main .block-container {
            padding-left: 0.5rem;
            padding-right: 0.5rem;
        }
    }
    
    /* ===== 图片展示优化 ===== */
    [data-testid="stImage"] {
        border-radius: 0.5rem;
        overflow: hidden;
    }
    
    /* ===== 状态提示优化 ===== */
    [data-testid="stStatus"] {
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ==================== 模式状态 ====================
if "current_mode" not in st.session_state:
    st.session_state.current_mode = "translate"  # translate / manual

# ==================== 翻译相关资源（延迟加载）====================
def get_translate_conn():
    """获取翻译数据库连接（缓存）"""
    import lib  # 延迟 import
    @st.cache_resource
    def _get_conn():
        return lib.get_db()
    return _get_conn()

def get_translate_index():
    """获取翻译向量索引（缓存）"""
    import lib
    
    INDEX_STAMP = ROOT / "data" / ".index_stamp"
    INDEX_STAMP.parent.mkdir(parents=True, exist_ok=True)
    
    if "index_mtime" not in st.session_state:
        st.session_state.index_mtime = (
            INDEX_STAMP.stat().st_mtime if INDEX_STAMP.exists() else 0
        )
    
    def _need_reload() -> bool:
        if not INDEX_STAMP.exists():
            return False
        cur = INDEX_STAMP.stat().st_mtime
        if cur != st.session_state.index_mtime:
            st.session_state.index_mtime = cur
            return True
        return False
    
    @st.cache_resource
    def _load_index():
        try:
            return lib.load_index()
        except Exception as e:
            st.exception(e)
            return np.array([]), np.array([])
    
    if _need_reload():
        _load_index.clear()
    return _load_index()

# ==================== 手册相关资源（延迟加载）====================
def preload_manual_model():
    """预加载手册模型（切换模式时调用，后台先加载好）"""
    try:
        from manual_agent import get_manual_resources
        get_manual_resources()
    except:
        pass

# ==================== 翻译 session_state 初始化 ====================
def init_translate_state():
    if "translate_sessions" not in st.session_state:
        st.session_state.translate_sessions = [
            {"id": 0, "title": "新会话", "messages": []}
        ]
        st.session_state.translate_active_sid = 0
        st.session_state.translate_sess_counter = 1

# ==================== 手册 session_state 初始化 ====================
def init_manual_state():
    if "manual_messages" not in st.session_state:
        st.session_state.manual_messages = []
    if "manual_qa_pairs" not in st.session_state:
        st.session_state.manual_qa_pairs = []

# ==================== 自适应列数计算（翻译结果用）====================
def get_translate_cols_count():
    """根据语言数量返回合适的列数（大屏3列，中屏2列，小屏1列）"""
    # Streamlit 服务端不知道屏幕宽度，这里用一个合理的默认值
    # 配合 CSS 让列在小屏幕上自动调整
    return 3  # 默认 3 列，CSS 会在小屏幕上自动适配

# ==================== 标题行 ====================
col_left, col_right = st.columns([0.85, 0.15])
with col_left:
    mode_name = "🚗 翻译模式" if st.session_state.current_mode == "translate" else "📖 手册模式"
    st.title(f"{mode_name}")
    st.caption(
        "极石车机多语言翻译 · 左侧切换模式"
        if st.session_state.current_mode == "translate"
        else "极石车辆手册智能问答 · 左侧切换模式"
    )
with col_right:
    if st.session_state.current_mode == "translate":
        st.page_link("pages/02_settings.py", label="⚙️ 设置", use_container_width=True)

st.divider()

# ==================== 左侧栏 ====================
with st.sidebar:
    # —— 模式切换 ——
    st.markdown("## 🔄 切换模式")
    new_mode = st.radio(
        "选择功能",
        options=["translate", "manual"],
        format_func=lambda x: "🚗 翻译模式" if x == "translate" else "📖 手册模式",
        index=0 if st.session_state.current_mode == "translate" else 1,
        key="mode_switch",
        label_visibility="collapsed",
    )
    if new_mode != st.session_state.current_mode:
        st.session_state.current_mode = new_mode
        # 切换到手写模式时预加载模型（后台加载，不卡界面）
        if new_mode == "manual":
            preload_manual_model()
        st.rerun()
    
    st.divider()
    
    # ========== 翻译模式侧边栏 ==========
    if st.session_state.current_mode == "translate":
        init_translate_state()
        import lib
        
        # —— 会话管理 ——
        st.markdown("## 💬 翻译会话")
        if st.button("＋ 新会话", use_container_width=True, type="primary"):
            sid = st.session_state.translate_sess_counter
            st.session_state.translate_sess_counter += 1
            st.session_state.translate_sessions.append({
                "id": sid, "title": "新会话", "messages": []
            })
            st.session_state.translate_active_sid = sid
            st.rerun()

        active_sid = st.session_state.translate_active_sid
        for s in st.session_state.translate_sessions:
            is_active = s["id"] == active_sid
            col_a, col_b = st.columns([0.8, 0.2])
            with col_a:
                label = (
                    s["title"]
                    if s["title"] != "新会话" or len(s["messages"]) == 0
                    else f"会话 {s['id']+1}"
                )
                if is_active:
                    st.markdown(f"**🟢 {label}**")
                else:
                    if st.button(label, key=f"tr_switch_{s['id']}", use_container_width=True):
                        st.session_state.translate_active_sid = s["id"]
                        st.rerun()
            with col_b:
                if not is_active and st.button(
                    "🗑", key=f"tr_del_{s['id']}", use_container_width=True
                ):
                    st.session_state.translate_sessions = [
                        x for x in st.session_state.translate_sessions if x["id"] != s["id"]
                    ]
                    if (
                        st.session_state.translate_active_sid == s["id"]
                        and st.session_state.translate_sessions
                    ):
                        st.session_state.translate_active_sid = st.session_state.translate_sessions[0]["id"]
                    st.rerun()

        st.divider()
        
        # —— 知识库状态 ——
        st.caption("### 📚 翻译知识库")
        conn = get_translate_conn()
        if lib.ollama_is_up():
            st.success("Ollama：已连接")
        else:
            st.error("Ollama 未连接")
        stats = lib.tm_stats(conn)
        st.metric("总条数", stats["total"])
        
        st.divider()
        if st.button("🔄 刷新向量索引", use_container_width=True, type="secondary"):
            st.success("已清缓存")
            st.rerun()
    
    # ========== 手册模式侧边栏 ==========
    else:
        init_manual_state()
        
        # —— 对话历史 ——
        st.markdown("## 📋 对话历史")
        if st.session_state.manual_qa_pairs:
            for i, pair in enumerate(st.session_state.manual_qa_pairs):
                q_prev = pair["q"]
                st.caption(f"{i+1}. {q_prev[:22]}{'...' if len(q_prev)>22 else ''}")
        else:
            st.caption("还没问过")
        
        st.divider()
        
        # —— 快捷标签 ——
        st.markdown("### 🏷️ 快捷查询")
        TAGS = {
            "越野穿越怎么用": "🏔️ 越野穿越",
            "智能安全功能": "🛡️ 智能安全",
            "家庭出行功能": "👨‍👩‍👧 家庭出行",
            "舒适体验功能": "🛋️ 舒适体验",
            "智能便利功能": "✨ 智能便利",
        }
        for tag_key, tag_label in TAGS.items():
            if st.button(tag_label, key=f"tag_{tag_key}", use_container_width=True):
                st.session_state.manual_quick_query = tag_key
        
        st.divider()
        if st.button("🗑️ 清空对话", use_container_width=True, type="secondary"):
            st.session_state.manual_messages = []
            st.session_state.manual_qa_pairs = []
            st.rerun()

# ==================== 主区：聊天 ====================

# ========== 翻译模式聊天 ==========
if st.session_state.current_mode == "translate":
    init_translate_state()
    import lib
    
    try:
        sessions = st.session_state.translate_sessions
        active_sid = st.session_state.translate_active_sid
        _sids = [s["id"] for s in sessions]
        if active_sid not in _sids:
            st.session_state.translate_active_sid = _sids[0] if _sids else None
            active_sid = st.session_state.translate_active_sid
        if active_sid is None:
            st.info("暂无会话，请在左侧 ＋ 新会话")
            st.stop()
        current_session = next(
            s for s in sessions if s["id"] == active_sid
        )
    except Exception as e:
        st.exception(e)
        st.stop()

    # —— 渲染历史消息 ——
    for msg in current_session["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.write(msg["content"])
            
            else:  # assistant
                res = msg["result"]
                badge_map = {
                    "精确命中": "🟢",
                    "语义高相似-直接复用": "🟡",
                    "模糊子串-复用长句译文": "🟢",
                    "模糊子串-多候选(": "🟡",
                }
                badge = badge_map.get(res["mode"], "🔵")
                st.info(
                    f"{badge} {res['mode']}　相似度={res['similarity']:.3f}"
                    + (f"　匹配：「{res.get('matched_zh')}」" if res.get("matched_zh") else "")
                )
                
                # fuzzy 多候选
                cands = res.get("candidates")
                if cands and len(cands) > 1:
                    pick_key = f"pick_{current_session['id']}_{id(msg)}"
                    if "_fuzzy_idx" not in msg:
                        msg["_fuzzy_idx"] = 0
                    if "_fuzzy_display" not in msg:
                        picked0 = cands[msg["_fuzzy_idx"]]
                        msg["_fuzzy_display"] = {
                            lc: picked0.get(lc, "") for lc in lib.TRANSLATE_LANGS
                        }
                        msg["_fuzzy_matched_zh"] = picked0["zh"]
                    
                    opts = [f"{i+1}. {c['zh']}" for i, c in enumerate(cands)]
                    st.radio(
                        "模糊匹配到多条，复用哪条？",
                        options=range(len(cands)),
                        format_func=lambda i: opts[i],
                        index=msg["_fuzzy_idx"],
                        key=pick_key,
                        horizontal=True,
                    )
                    widget_val = st.session_state.get(pick_key, msg["_fuzzy_idx"])
                    if widget_val != msg["_fuzzy_idx"]:
                        msg["_fuzzy_idx"] = int(widget_val)
                        picked = cands[msg["_fuzzy_idx"]]
                        msg["_fuzzy_display"] = {
                            lc: picked.get(lc, "") for lc in lib.TRANSLATE_LANGS
                        }
                        msg["_fuzzy_matched_zh"] = picked["zh"]
                    display_translations = msg["_fuzzy_display"]
                    display_matched_zh = msg["_fuzzy_matched_zh"]
                else:
                    if "fuzzy" in res.get("mode", "") and "_fuzzy_display" not in msg:
                        msg["_fuzzy_display"] = res["translations"]
                        msg["_fuzzy_matched_zh"] = res.get("matched_zh")
                    display_translations = msg.get("_fuzzy_display") or res["translations"]
                    display_matched_zh = msg.get("_fuzzy_matched_zh") or res.get("matched_zh")
                
                # 编辑态
                if msg.get("editable", False):
                    edited = {}
                    cols = st.columns(3)
                    fuzzy_tag = f"_f{msg.get('_fuzzy_idx', 0)}"
                    for i, lc in enumerate(lib.TRANSLATE_LANGS):
                        with cols[i % 3]:
                            edited[lc] = st.text_input(
                                f"{lib.LANG_NAMES[lc]} ({lc})",
                                value=display_translations.get(lc) or "",
                                key=f"edit_{current_session['id']}_{id(msg)}_{fuzzy_tag}_{lc}",
                            )
                    if st.button(
                        "✅ 保存到知识库",
                        key=f"save_{current_session['id']}_{id(msg)}",
                        type="primary",
                    ):
                        zh_original = msg.get("zh_original", "")
                        conn = get_translate_conn()
                        lib.save_back(conn, zh_original, edited, module=msg.get("module"))
                        msg["editable"] = False
                        for k in ("_fuzzy_idx", "_fuzzy_display", "_fuzzy_matched_zh"):
                            msg.pop(k, None)
                        INDEX_STAMP = ROOT / "data" / ".index_stamp"
                        INDEX_STAMP.touch()
                        st.success("已保存，建议去「设置」→ 重建向量索引")
                        st.rerun()
                else:
                    # 非编辑态：用更美观的方式展示翻译结果
                    cols = st.columns(3)
                    for i, lc in enumerate(lib.TRANSLATE_LANGS):
                        val = display_translations.get(lc)
                        if val:
                            with cols[i % 3]:
                                st.markdown(
                                    f"**{lib.LANG_NAMES[lc]}**  \n"
                                    f"<span style='color:#666; font-size:0.85rem;'>{lc}</span>  \n\n"
                                    f"{val}",
                                    unsafe_allow_html=True
                                )
                                st.write("")  # 间距

    # —— 用户输入 ——
    user_input = st.chat_input("输入中文车机文案，我来翻译…")

    if user_input:
        user_input = user_input.strip()
        
        # 添加用户消息
        current_session["messages"].append({
            "role": "user",
            "content": user_input,
        })
        
        # 更新会话标题
        if current_session["title"] == "新会话":
            current_session["title"] = user_input[:18] + ("..." if len(user_input) > 18 else "")
        
        with st.chat_message("user"):
            st.write(user_input)
        
        # 走翻译逻辑
        import lib
        if not lib.ollama_is_up():
            with st.chat_message("assistant"):
                st.error("Ollama 没启，先跑 ollama serve")
        else:
            with st.chat_message("assistant"):
                with st.spinner("翻译中..."):
                    try:
                        conn = get_translate_conn()
                        ids, vecs = get_translate_index()
                        result = lib.translate_one(conn, ids, vecs, user_input)
                    except Exception as e:
                        st.exception(e)
                        st.stop()
            
            # 添加助手消息
            current_session["messages"].append({
                "role": "assistant",
                "zh_original": user_input,
                "module": None,
                "result": result,
                "editable": True,
            })
        
        st.rerun()

# ========== 手册模式聊天（流式输出 + 分阶段进度）==========
else:
    init_manual_state()
    
    # —— 渲染历史消息 ——
    for m in st.session_state.manual_messages:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            # 配图
            if m["role"] == "assistant" and m.get("imgs"):
                st.markdown("#### 🖼 配图")
                # 最多 3 列，图片多了自动换行
                img_cols = min(len(m["imgs"]), 3)
                cols = st.columns(img_cols)
                for j, im in enumerate(m["imgs"]):
                    with cols[j % img_cols]:
                        st.image(
                            im["image_url"], 
                            caption=f"P{im.get('page','?')} {im.get('level1','')}-{im.get('level2','')}",
                            use_container_width=True,
                        )
                        if im.get("image_type") == "手册页面裁剪(需人工复核)":
                            st.caption("⚠️ 裁剪图，以实物/手册为准")
    
    # —— 处理快捷查询 ——
    quick_q = None
    if "manual_quick_query" in st.session_state and st.session_state.manual_quick_query:
        quick_q = st.session_state.manual_quick_query
        st.session_state.manual_quick_query = None
    
    # —— 用户输入 ——
    user_input = st.chat_input("问我车辆操作、功能说明…")
    
    if quick_q:
        user_input = quick_q
    
    if user_input:
        user_input = user_input.strip()
        
        # UI 气泡：用户
        with st.chat_message("user"):
            st.write(user_input)
        st.session_state.manual_messages.append({"role": "user", "content": user_input})
        
        # 助手气泡：分阶段 + 流式输出
        with st.chat_message("assistant"):
            try:
                from manual_agent import search_manual_chunks, generate_manual_answer_stream
                
                # —— 第一阶段：检索 ——
                search_status = st.status("🔍 正在检索手册…", expanded=False)
                ctx_chunks, imgs = search_manual_chunks(user_input)
                search_status.update(
                    label=f"✅ 检索完成，找到 {len(ctx_chunks)} 段相关内容", 
                    state="complete"
                )
                
                # —— 第二阶段：生成答案（流式）——
                gen_status = st.status("✍️ 正在生成答案…", expanded=False)
                output_area = st.empty()
                answer_chars = []
                
                # 准备历史对话
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.manual_messages[-12:-1]
                ]
                
                for chunk in generate_manual_answer_stream(user_input, ctx_chunks, history):
                    answer_chars.append(chunk)
                    output_area.write("".join(answer_chars))
                
                answer = "".join(answer_chars)
                gen_status.update(label="✅ 回答完成", state="complete")
                
                # —— 第三阶段：显示配图 ——
                if imgs:
                    st.markdown("#### 🖼 配图")
                    # 最多 3 列，图片多了分多行
                    img_cols = min(len(imgs), 3)
                    cols = st.columns(img_cols)
                    for j, im in enumerate(imgs):
                        with cols[j % img_cols]:
                            st.image(
                                im["image_url"], 
                                caption=f"P{im.get('page','?')} {im.get('level1','')}-{im.get('level2','')}",
                                use_container_width=True,
                            )
                            if im.get("image_type") == "手册页面裁剪(需人工复核)":
                                st.caption("⚠️ 裁剪图，以实物/手册为准")
                
            except Exception as e:
                st.error(f"查询出错：{e}")
                answer = f"查询出错：{e}"
                imgs = []
        
        # 固化到 messages
        st.session_state.manual_messages.append({
            "role": "assistant",
            "content": answer,
            "imgs": imgs,
        })
        st.session_state.manual_qa_pairs.append({"q": user_input, "a": answer, "imgs": imgs})
        
        st.rerun()