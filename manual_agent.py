# scripts/manual_agent.py（优化版：查询扩展 + 缓存 + 多路召回）
from typing import List, Dict, Generator
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from pathlib import Path
from collections import OrderedDict

# ========== 路径 ==========
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"

# ========== 资源（单例）==========
_embeddings = None
_db = None
_llm = None

def get_manual_resources():
    """获取手册相关资源（单例，第一次调用时加载）"""
    global _embeddings, _db, _llm
    if _db is None:
        _embeddings = OllamaEmbeddings(model="nomic-embed-text")
        _db = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=_embeddings)
        _llm = Ollama(model="adamas-agent")
    return _db, _llm

def preload_manual_model():
    """预加载模型（切换模式时调用，让模型先加载好）"""
    get_manual_resources()

# ========== 查询扩展缓存 ==========
# 用 OrderedDict 实现简单的 LRU 缓存，最多存 100 条
_query_expand_cache: OrderedDict = OrderedDict()
MAX_CACHE_SIZE = 100

def get_cached_expand(query: str) -> List[str] | None:
    """从缓存获取扩展结果，没有返回 None"""
    key = query.strip()
    if key in _query_expand_cache:
        # 命中缓存，移到最后（表示最近使用）
        _query_expand_cache.move_to_end(key)
        return _query_expand_cache[key]
    return None

def set_cached_expand(query: str, expanded: List[str]):
    """存入缓存"""
    key = query.strip()
    _query_expand_cache[key] = expanded
    _query_expand_cache.move_to_end(key)
    # 超过上限就删掉最老的
    if len(_query_expand_cache) > MAX_CACHE_SIZE:
        _query_expand_cache.popitem(last=False)

def clear_expand_cache():
    """清空缓存（需要的话可以调用）"""
    _query_expand_cache.clear()

# ========== 查询扩展：把用户问题扩展成多个相关查询 ==========
def expand_query(query: str, use_cache: bool = True) -> List[str]:
    """
    用 LLM 把用户问题扩展成 3-5 个相关查询词，用于多路召回
    比如"座椅" → ["座椅", "安全座椅", "儿童座椅", "婴儿座椅", "座椅安装"]
    
    use_cache: 是否使用缓存（相同问题直接返回缓存结果）
    """
    # 先查缓存
    if use_cache:
        cached = get_cached_expand(query)
        if cached is not None:
            return cached
    
    # 缓存没有，调用 LLM 扩展
    _, llm = get_manual_resources()
    
    prompt = f"""用户问了一个关于车辆手册的问题："{query}"

请生成 3-5 个相关的查询关键词或短语，用于在手册里检索相关内容。
要求：
1. 包含原问题本身
2. 包含相关的同义词、近义词、相关概念
3. 考虑汽车领域的专业术语
4. 每行一个，不要编号，不要解释

比如用户问"座椅"，你可以输出：
座椅
安全座椅
儿童座椅
婴儿座椅
座椅安装
"""
    
    result = llm.invoke(prompt)
    queries = [line.strip() for line in result.strip().split('\n') if line.strip()]
    
    # 确保原问题在里面
    if query not in queries:
        queries.insert(0, query)
    
    # 去重，最多 5 个
    seen = set()
    unique_queries = []
    for q in queries:
        if q not in seen and len(q) > 1:
            seen.add(q)
            unique_queries.append(q)
        if len(unique_queries) >= 5:
            break
    
    final_queries = unique_queries if unique_queries else [query]
    
    # 存入缓存
    if use_cache:
        set_cached_expand(query, final_queries)
    
    return final_queries

# ========== 检索（多路召回 + 去重）==========
def search_manual_chunks(query: str, k: int = 4, use_cache: bool = True) -> tuple[List[str], List[Dict]]:
    """
    检索手册相关片段和图片
    k=4，比之前多，配合查询扩展召回更多
    use_cache: 查询扩展是否使用缓存
    """
    db, _ = get_manual_resources()
    
    # 1. 查询扩展（带缓存）
    expanded_queries = expand_query(query, use_cache=use_cache)
    
    # 2. 多路检索
    all_docs = []
    all_scores = []
    
    for q in expanded_queries:
        results = db.similarity_search_with_score(q, k=k)
        for doc, score in results:
            # 用文档内容去重（前80字作为唯一标识，更准确）
            doc_id = doc.page_content[:80]
            if doc_id not in [d.page_content[:80] for d in all_docs]:
                all_docs.append(doc)
                all_scores.append(score)
    
    # 3. 按相似度排序，取前 k*2 个
    paired = list(zip(all_docs, all_scores))
    paired.sort(key=lambda x: x[1])  # 分数越低越相似
    top_docs = [doc for doc, score in paired[:k*2]]
    
    # 4. 提取上下文和图片
    ctx_chunks = []
    imgs = []
    seen_imgs = set()
    
    for doc in top_docs:
        m = doc.metadata
        ctx_chunks.append(
            f"[P{m.get('page','?')}]{m.get('level1','')}-{m.get('level2','')} {doc.page_content}"
        )
        if m.get("image_url") and m["image_url"] not in seen_imgs:
            seen_imgs.add(m["image_url"])
            imgs.append(m)
    
    return ctx_chunks, imgs

# ========== 生成答案（流式）==========
def generate_manual_answer_stream(
    query: str, 
    ctx_chunks: List[str], 
    history: List[Dict] = None
) -> Generator[str, None, None]:
    """
    流式生成答案，逐字返回
    """
    _, llm = get_manual_resources()
    
    # 历史对话
    history_lines = []
    if history:
        for mm in history[-12:]:
            who = "用户" if mm["role"] == "user" else "助手"
            history_lines.append(f"{who}：{mm['content']}")
    history_block = "\n".join(history_lines) if history_lines else "（无）"
    
    prompt = f"""你是极石ADAMAS车辆手册助手，只根据【当前检索上下文】回答，不要编造。
可参考【历史对话】避免重复。

重要：回答时要主动联想相关概念。比如用户问"座椅"，你也要提到安全座椅、儿童座椅等相关内容；用户问"空调"，你也要提到座椅加热、通风等相关功能。

【历史对话】
{history_block}

【当前检索上下文】
{"---".join(ctx_chunks)}

【用户当前问】
{query}

回答要求：
1. 结论/步骤/卖点先给
2. 主动联想并提及相关的功能、部件（如果上下文里有）
3. 末尾括号标：手册 Px，配图说明
4. 裁剪图标"以实物/手册为准"
"""
    
    for chunk in llm.stream(prompt):
        yield chunk

# ========== 一次性生成（备用）==========
def generate_manual_answer(query: str, ctx_chunks: List[str], history: List[Dict] = None) -> str:
    return "".join(generate_manual_answer_stream(query, ctx_chunks, history))

# ========== 统一入口（一次性，备用）==========
def query_manual(query: str, history: List[Dict] = None) -> Dict:
    ctx_chunks, imgs = search_manual_chunks(query)
    answer = generate_manual_answer(query, ctx_chunks, history)
    return {
        "answer": answer,
        "imgs": imgs,
        "ctx_chunks": ctx_chunks,
    }