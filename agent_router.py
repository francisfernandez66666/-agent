# scripts/agent_router.py
from typing import Literal

def detect_intent(user_input: str) -> Literal["translate", "manual", "chat"]:
    """
    意图识别：判断用户要翻译、查手册还是闲聊
    """
    text = user_input.strip()
    text_lower = text.lower()
    
    # ========== 明确的翻译指令 ==========
    translate_explicit = [
        "翻译", "译成", "英文怎么说", "日语怎么说", "韩语怎么说",
        "translate", "多语言", "九语", "9语", "各国语言",
    ]
    if any(k in text_lower for k in translate_explicit):
        return "translate"
    
    # ========== 明确的手册查询 ==========
    manual_explicit = [
        "手册", "说明书", "怎么用", "怎么操作", "怎么设置", "怎么开",
        "怎么关", "在哪", "步骤", "图解", "图片", "示意图", "功能介绍",
        "按钮", "仪表盘", "中控", "座椅", "空调", "导航",
    ]
    if any(k in text_lower for k in manual_explicit):
        return "manual"
    
    # 以问号结尾的问句 → 大概率查手册
    if text.endswith(("？", "?")) and len(text) > 3:
        return "manual"
    
    # ========== 翻译默认规则 ==========
    # 纯中文短句（< 20字），没有明显的手册特征 → 当翻译处理
    if len(text) <= 20:
        # 排除明显的闲聊
        chat_words = ["你好", "在吗", "谢谢", "再见", "嗨", "hi", "hello"]
        if not any(w in text_lower for w in chat_words):
            # 排除明显的手册查询词
            if not any(k in text_lower for k in manual_explicit):
                return "translate"
    
    # ========== 默认闲聊 ==========
    return "chat"
