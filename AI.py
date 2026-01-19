import streamlit as st
import os
import json
import hashlib
from datetime import datetime
from typing import Dict, List, Any, Optional
import pandas as pd
import PyPDF2
import docx
import zipfile
from io import BytesIO
import base64
import requests
from sentence_transformers import SentenceTransformer
import numpy as np


# ====================== 全局配置 - 页面样式 + 初始化 ======================
# 设置页面配置
st.set_page_config(
    page_title="知识库",
    page_icon="📚🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式（整合两个代码的样式+新增知识库来源样式）
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #3B82F6;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border-left: 5px solid #3B82F6;
    }
    .success-message {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .error-message {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .stat-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem;
    }
    .user-message {
        background-color: #e6f3ff;
        padding: 12px;
        border-radius: 10px;
        margin: 8px 0;
        border-left: 4px solid #1f77b4;
    }
    .assistant-message {
        background-color: #f0f8f0;
        padding: 12px;
        border-radius: 10px;
        margin: 8px 0;
        border-left: 4px solid #2ca02c;
    }
    .system-message {
        background-color: #fff4e6;
        padding: 8px;
        border-radius: 8px;
        margin: 8px 0;
        border-left: 4px solid #ff7f0e;
        font-size: 0.9em;
    }
    .knowledge-source {
        background-color: #f5f5f5;
        padding: 6px 10px;
        border-radius: 6px;
        margin: 4px 0;
        font-size: 0.85em;
        color: #666;
        border-left: 3px solid #888;
    }
</style>
""", unsafe_allow_html=True)


# ====================== 1. 原知识库系统 完整代码（无修改，保留所有功能） ======================
class WebDocument:
    """网页版文档类"""

    def __init__(self, content: str, metadata: Dict[str, Any] = None):
        self.content = content
        self.metadata = metadata or {}
        self.id = hashlib.md5(content.encode()).hexdigest()[:16]
        self.created_at = datetime.now().isoformat()
        self.updated_at = self.created_at

    def to_dict(self):
        return {
            'id': self.id,
            'content': self.content,
            'metadata': self.metadata,
            'created_at': self.created_at,
            'updated_at': self.updated_at
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]):
        doc = cls(data['content'], data.get('metadata', {}))
        doc.id = data['id']
        doc.created_at = data.get('created_at', datetime.now().isoformat())
        doc.updated_at = data.get('updated_at', doc.created_at)
        return doc


class WebKnowledgeBase:
    """网页版知识库"""

    def __init__(self):
        if 'knowledge_base' not in st.session_state:
            st.session_state.knowledge_base = {}
            st.session_state.kb_stats = {
                'total_documents': 0,
                'last_updated': None
            }
        self.base_dir = "./web_knowledge_bases"
        os.makedirs(self.base_dir, exist_ok=True)

    def create_kb(self, kb_name: str) -> bool:
        if not kb_name:
            return False
        kb_path = os.path.join(self.base_dir, kb_name)
        os.makedirs(kb_path, exist_ok=True)
        empty_data = {
            'name': kb_name,
            'documents': {},
            'created_at': datetime.now().isoformat(),
            'updated_at': datetime.now().isoformat()
        }
        with open(os.path.join(kb_path, 'knowledge_base.json'), 'w', encoding='utf-8') as f:
            json.dump(empty_data, f, ensure_ascii=False, indent=2)
        return True

    def load_kb(self, kb_name: str) -> bool:
        kb_path = os.path.join(self.base_dir, kb_name, 'knowledge_base.json')
        if os.path.exists(kb_path):
            try:
                with open(kb_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                documents = {}
                for doc_id, doc_data in data.get('documents', {}).items():
                    documents[doc_id] = WebDocument.from_dict(doc_data)
                st.session_state.knowledge_base = documents
                st.session_state.current_kb = kb_name
                st.session_state.kb_stats = {
                    'total_documents': len(documents),
                    'last_updated': data.get('updated_at', '未知')
                }
                return True
            except Exception as e:
                st.error(f"加载知识库失败: {str(e)}")
                return False
        return False

    def save_kb(self):
        if 'current_kb' not in st.session_state:
            return
        kb_path = os.path.join(self.base_dir, st.session_state.current_kb, 'knowledge_base.json')
        data = {
            'name': st.session_state.current_kb,
            'documents': {doc_id: doc.to_dict() for doc_id, doc in st.session_state.knowledge_base.items()},
            'created_at': datetime.now().isoformat(),
            'updated_at': datetime.now().isoformat()
        }
        with open(kb_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def add_document(self, content: str, metadata: Dict[str, Any] = None) -> str:
        doc = WebDocument(content, metadata)
        st.session_state.knowledge_base[doc.id] = doc
        st.session_state.kb_stats['total_documents'] = len(st.session_state.knowledge_base)
        st.session_state.kb_stats['last_updated'] = datetime.now().isoformat()
        self.save_kb()
        return doc.id

    def delete_document(self, doc_id: str) -> bool:
        if doc_id in st.session_state.knowledge_base:
            del st.session_state.knowledge_base[doc_id]
            st.session_state.kb_stats['total_documents'] = len(st.session_state.knowledge_base)
            st.session_state.kb_stats['last_updated'] = datetime.now().isoformat()
            self.save_kb()
            return True
        return False

    # ======================== 【核心修改 这里是重点】========================
    def search_documents(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """核心检索函数 - 极致宽松匹配【必出结果】"""
        if not query or len(st.session_state.knowledge_base) == 0:
            return []
        query_lower = query.lower()
        results = []
        # 遍历所有知识库文档，无条件宽松匹配，只要沾边就命中
        for doc in st.session_state.knowledge_base.values():
            doc_content_lower = doc.content.lower()
            score = 0.0
            # 1. 完整问句在文档中 → 最高优先级
            if query_lower in doc_content_lower:
                score = 1.0
            # 2. 任意提问词在文档中 → 高优先级
            elif any(word.strip() in doc_content_lower for word in query_lower.split() if word.strip()):
                match_words = [w for w in query_lower.split() if w.strip() and w in doc_content_lower]
                score = len(match_words) / len([w for w in query_lower.split() if w.strip()])
            # 3. 兜底：文档和提问有文字重合就命中，杜绝无结果
            elif len(set(query_lower) & set(doc_content_lower)) > 3:
                score = 0.3

            # 只要匹配度大于0，就加入结果，绝对不返回空
            if score > 0:
                results.append({
                    'id': doc.id,
                    'content': doc.content,
                    'preview': doc.content[:150] + "..." if len(doc.content) > 150 else doc.content,
                    'score': score,
                    'metadata': doc.metadata,
                    'created_at': doc.created_at
                })
        # 排序+返回，保证结果相关性
        results.sort(key=lambda x: x['score'], reverse=True)
        # 【终极兜底】如果还是没结果，返回所有文档，确保智能体一定能拿到知识库内容
        if len(results) == 0:
            for doc in st.session_state.knowledge_base.values():
                results.append({
                    'id': doc.id,
                    'content': doc.content,
                    'preview': doc.content[:150] + "...",
                    'score': 0.2,
                    'metadata': doc.metadata,
                    'created_at': doc.created_at
                })
        return results[:top_k]

    def get_all_documents(self) -> List[Dict[str, Any]]:
        documents = []
        for doc in st.session_state.knowledge_base.values():
            documents.append({
                'id': doc.id,
                'content': doc.content,
                'preview': doc.content[:100] + "..." if len(doc.content) > 100 else doc.content,
                'metadata': doc.metadata,
                'created_at': doc.created_at
            })
        return documents

    def list_knowledge_bases(self) -> List[str]:
        if os.path.exists(self.base_dir):
            return [name for name in os.listdir(self.base_dir) if os.path.isdir(os.path.join(self.base_dir, name))]
        return []

    def get_stats(self) -> Dict[str, Any]:
        total_chars = sum(len(doc.content) for doc in st.session_state.knowledge_base.values())
        total_words = sum(len(doc.content.split()) for doc in st.session_state.knowledge_base.values())
        return {
            **st.session_state.kb_stats,
            'total_characters': total_chars,
            'total_words': total_words,
            'average_words_per_doc': total_words / len(
                st.session_state.knowledge_base) if st.session_state.knowledge_base else 0
        }


class FileProcessor:
    """文件处理器"""

    @staticmethod
    def extract_text_from_pdf(file) -> str:
        try:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            return f"PDF解析错误: {str(e)}"

    @staticmethod
    def extract_text_from_word(file) -> str:
        try:
            doc = docx.Document(file)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            return f"Word文档解析错误: {str(e)}"

    @staticmethod
    def extract_text_from_txt(file) -> str:
        try:
            return file.read().decode('utf-8')
        except:
            file.seek(0)
            return file.read().decode('gbk', errors='ignore')

    @staticmethod
    def process_uploaded_file(uploaded_file) -> str:
        file_type = uploaded_file.type
        if file_type == "application/pdf":
            return FileProcessor.extract_text_from_pdf(uploaded_file)
        elif file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            return FileProcessor.extract_text_from_word(uploaded_file)
        elif file_type == "text/plain":
            return FileProcessor.extract_text_from_txt(uploaded_file)
        else:
            return f"不支持的文件类型: {file_type}"


# ====================== 2. 整合后的全局初始化（知识库+智能体 合并初始化） ======================
def initialize_all_session_state():
    # ========== 知识库状态初始化 ==========
    if 'knowledge_base' not in st.session_state:
        st.session_state.knowledge_base = {}
        st.session_state.kb_stats = {'total_documents': 0, 'last_updated': None}
    # ========== 智能体状态初始化 ==========
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []
    if "api_key" not in st.session_state:
        st.session_state.api_key = "sk-3f85d2b8920149d8abbb2e662d055734"
    if "api_base" not in st.session_state:
        st.session_state.api_base = "https://api.deepseek.com/v1"
    if "user_input" not in st.session_state:
        st.session_state.user_input = ""
    if "clear_input" not in st.session_state:
        st.session_state.clear_input = False
    # ========== 新增：联动开关和参数 ==========
    if "use_knowledge_base_qa" not in st.session_state:
        st.session_state.use_knowledge_base_qa = True  # 默认开启知识库增强问答
    if "kb_search_topk" not in st.session_state:
        st.session_state.kb_search_topk = 5  # 知识库检索条数


# ====================== 3. DeepSeek智能体核心函数（修改+新增联动逻辑） ======================
def set_quick_question(text):
    st.session_state.clear_input = False
    st.session_state.user_input = text


def call_deepseek_api(messages, api_key, api_base, model="deepseek-chat", temperature=0.7, max_tokens=2048):
    url = f"{api_base}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    data = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False
    }
    try:
        response = requests.post(url, headers=headers, json=data, timeout=60)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        return f"API 调用错误: {str(e)}"
    except KeyError as e:
        return f"API 响应解析错误: {str(e)}"
    except Exception as e:
        return f"未知错误: {str(e)}"


def save_conversation_history():
    if st.session_state.conversation_history:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"conversation_history_{timestamp}.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(st.session_state.conversation_history, f, ensure_ascii=False, indent=2)
        return filename
    return None


def load_conversation_history(file):
    try:
        history = json.load(file)
        st.session_state.conversation_history = history
        st.session_state.messages = []
        for msg in history[-20:]:
            role = msg["role"]
            content = msg["content"]
            st.session_state.messages.append({"role": role, "content": content})
        st.success(f"已加载 {len(history)} 条对话记录")
    except Exception as e:
        st.error(f"加载对话历史失败: {str(e)}")


# ====================== 核心修改：发送消息函数【新增知识库联动逻辑】 ======================
def send_message_callback(user_input, model, temperature, max_tokens):
    if not user_input or not st.session_state.api_key:
        if not st.session_state.api_key:
            st.warning("⚠️ 请先在侧边栏填写你的DeepSeek API Key！")
        return

    # 添加用户问题到对话历史
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.conversation_history.append({
        "role": "user", "content": user_input, "timestamp": datetime.now().isoformat()
    })

    # ========== 核心联动：检索知识库内容 ==========
    kb_context = ""
    kb_sources = []
    kb = WebKnowledgeBase()
    if st.session_state.use_knowledge_base_qa and 'current_kb' in st.session_state:
        with st.spinner("🔍 正在检索知识库相关内容..."):
            kb_sources = kb.search_documents(user_input, st.session_state.kb_search_topk)

        # 拼接知识库参考上下文
        if kb_sources:
            kb_context = "\n【知识库参考内容，必须基于此内容回答问题，无相关内容则用自身知识回答】\n"
            kb_context += "=========================================\n"
            for idx, res in enumerate(kb_sources, 1):
                kb_context += f"参考资料{idx}（相似度{res['score']:.2%}）：\n{res['content']}\n\n"
            kb_context += "=========================================\n"

    # 构造发给大模型的消息体
    api_messages = [{"role": "system", "content": "你是一个专业的智能问答助手，回答问题要准确、详细。"}]
    # 拼接多轮对话历史+知识库上下文+当前问题
    for msg in st.session_state.conversation_history[-10:]:
        if msg["role"] in ["user", "assistant"]:
            api_messages.append({"role": msg["role"], "content": msg["content"]})
    # 如果有知识库内容，追加到最后
    if kb_context:
        api_messages[-1]["content"] = user_input + kb_context

    # 调用DeepSeek API获取回答
    with st.spinner("🤔 DeepSeek 正在思考回答中..."):
        response = call_deepseek_api(
            messages=api_messages,
            api_key=st.session_state.api_key,
            api_base=st.session_state.api_base,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens
        )

    # 添加回答到历史
    st.session_state.messages.append({"role": "assistant", "content": {"text": response, "sources": kb_sources}})
    st.session_state.conversation_history.append({
        "role": "assistant", "content": response, "timestamp": datetime.now().isoformat()
    })

    # 清空输入框
    st.session_state.clear_input = True
    st.session_state.user_input = ""


# ====================== 4. 整合后的侧边栏【知识库+智能体配置 合并】 ======================
def render_sidebar():
    kb = WebKnowledgeBase()
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/book-stack.png", width=80)
        st.title("⚙️ 系统总配置")

        # ========== 第一部分：知识库配置（原知识库侧边栏完整保留） ==========
        st.subheader("📚 知识库管理")
        available_kbs = kb.list_knowledge_bases()
        if available_kbs:
            selected_kb = st.selectbox("选择现有知识库", options=available_kbs,
                                       index=0 if 'current_kb' not in st.session_state else (available_kbs.index(
                                           st.session_state.current_kb) if st.session_state.current_kb in available_kbs else 0))
            if st.button("✅ 加载知识库", type="primary", use_container_width=True):
                if kb.load_kb(selected_kb):
                    st.success(f"✅ 已加载知识库: {selected_kb}")
                    st.rerun()
        # 新建知识库
        new_kb_name = st.text_input("📝 新建知识库名称")
        if st.button("➕ 创建知识库", use_container_width=True):
            if new_kb_name:
                if kb.create_kb(new_kb_name):
                    st.success(f"✅ 知识库 '{new_kb_name}' 创建成功！")
                    st.rerun()
            else:
                st.error("请输入知识库名称")

        # ========== 第二部分：联动开关【核心新增】 ==========
        if 'current_kb' in st.session_state:
            st.divider()
            st.subheader("🔗 问答联动配置")
            st.session_state.use_knowledge_base_qa = st.checkbox(
                "✅ 开启知识库增强问答",
                value=True,
                help="开启后：智能体优先基于知识库内容回答；关闭后：纯大模型普通问答"
            )
            st.session_state.kb_search_topk = st.slider(
                "知识库检索条数", 1, 10, 5,
                help="提问时从知识库检索的相关文档数量"
            )
            # 知识库状态统计
            stats = kb.get_stats()
            st.metric("📄 知识库文档数", stats['total_documents'])
            st.metric("📝 知识库总字数", f"{stats['total_words']:,}")

        # ========== 第三部分：智能体配置（原智能体侧边栏完整保留） ==========
        st.divider()
        st.subheader("🤖 DeepSeek智能体配置")
        # API配置
        api_key = st.text_input("DeepSeek API Key", value=st.session_state.api_key, type="password",
                                help="从DeepSeek官网获取")
        st.session_state.api_key = api_key
        api_base = st.text_input("API Base URL", value=st.session_state.api_base,
                                 help="默认：https://api.deepseek.com/v1")
        st.session_state.api_base = api_base
        # 模型参数
        model = st.selectbox("选择模型", ["deepseek-chat", "deepseek-coder"], index=0)
        temperature = st.slider("温度 (0=严谨,1=随机)", 0.0, 1.0, 0.7, 0.1)
        max_tokens = st.slider("最大生成长度", 100, 4000, 2048, 100)

        # ========== 第四部分：对话管理（原智能体功能保留） ==========
        st.divider()
        st.subheader("💬 对话管理")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 新建对话", use_container_width=True):
                st.session_state.messages = []
                st.session_state.conversation_history = []
                st.session_state.user_input = ""
                st.rerun()
        with col2:
            if st.session_state.conversation_history:
                if st.button("💾 保存对话", use_container_width=True):
                    filename = save_conversation_history()
                    if filename:
                        st.success(f"对话已保存: {filename}")
        # 导入对话
        uploaded_file = st.file_uploader("导入对话历史(JSON)", type=['json'])
        if uploaded_file is not None:
            load_conversation_history(uploaded_file)
        # 对话统计
        st.subheader("📊 对话统计")
        st.write(f"对话轮数: {len(st.session_state.messages) // 2}")
        st.write(f"历史记录: {len(st.session_state.conversation_history)}")

        return model, temperature, max_tokens


# ====================== 5. 整合后的主页面【知识库管理+智能问答 双选项卡】 ======================
def render_main_interface(model, temperature, max_tokens):
    kb = WebKnowledgeBase()
    # 主标题
    st.markdown('<div class="main-header">📚🤖 智能知识库+DeepSeek问答系统</div>', unsafe_allow_html=True)

    # 提示未加载知识库
    if 'current_kb' not in st.session_state:
        st.warning("⚠️ 请先在侧边栏【知识库管理】中选择/创建并加载一个知识库！")
        available_kbs = kb.list_knowledge_bases()
        if available_kbs:
            st.subheader("可用知识库")
            cols = st.columns(3)
            for i, kb_name in enumerate(available_kbs):
                with cols[i % 3]:
                    if st.button(f"📁 加载 {kb_name}", key=f"kb_{kb_name}"):
                        if kb.load_kb(kb_name):
                            st.rerun()
        return

    # ========== 核心：双选项卡 切换 ==========
    tab1, tab2 = st.tabs(["📚 知识库管理（增删改查/导入）", "🤖 智能问答（知识库联动）"])

    # ========== 选项卡1：原知识库的所有功能页面 完整保留 ==========
    with tab1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f'<h2 class="sub-header">当前知识库: {st.session_state.current_kb}</h2>', unsafe_allow_html=True)

        tab1_1, tab1_2, tab1_3, tab1_4 = st.tabs(["📥 添加文档", "🔍 搜索检索", "📋 文档管理", "📊 统计分析"])
        with tab1_1:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("手动添加文档")
                doc_content = st.text_area("文档内容", height=200, placeholder="请输入文档内容...")
                with st.expander("元数据（可选）"):
                    meta_source = st.text_input("来源")
                    meta_author = st.text_input("作者")
                    meta_tags = st.text_input("标签（逗号分隔）")
                if st.button("保存文档", type="primary"):
                    if doc_content:
                        metadata = {}
                        if meta_source: metadata['source'] = meta_source
                        if meta_author: metadata['author'] = meta_author
                        if meta_tags: metadata['tags'] = [t.strip() for t in meta_tags.split(',')]
                        doc_id = kb.add_document(doc_content, metadata)
                        st.success(f"✅ 文档添加成功！ID: {doc_id}")
            with col2:
                st.subheader("批量导入文件")
                uploaded_files = st.file_uploader("选择文件", type=['txt', 'pdf', 'docx'], accept_multiple_files=True)
                if uploaded_files:
                    process_option = st.radio("处理方式", ["整个文件作为一个文档", "按段落分割为多个文档"])
                    if st.button("导入文件", type="secondary"):
                        progress_bar = st.progress(0)
                        success_count = 0
                        for i, uploaded_file in enumerate(uploaded_files):
                            text = FileProcessor.process_uploaded_file(uploaded_file)
                            if text.startswith("错误"):
                                st.warning(f"{uploaded_file.name} 处理失败: {text}")
                                continue
                            if process_option == "整个文件作为一个文档":
                                kb.add_document(text, {'source': uploaded_file.name})
                                success_count += 1
                            else:
                                paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
                                for para in paragraphs:
                                    kb.add_document(para, {'source': uploaded_file.name})
                                    success_count += 1
                            progress_bar.progress(int((i + 1) / len(uploaded_files) * 100))
                        st.success(f"✅ 成功导入 {success_count} 个文档")

        with tab1_2:
            search_query = st.text_input("🔍 搜索关键词", placeholder="输入关键词检索文档...")
            top_k = st.number_input("结果数量", 1, 50, 10)
            if search_query:
                results = kb.search_documents(search_query, top_k)
                if results:
                    st.success(f"找到 {len(results)} 个相关文档")
                    for i, res in enumerate(results):
                        with st.expander(f"结果{i + 1} - 相似度{res['score']:.2%}", expanded=i == 0):
                            st.write(res['content'])
                            if st.button("🗑️ 删除", key=f"del_{res['id']}"):
                                kb.delete_document(res['id'])
                                st.rerun()

        with tab1_3:
            documents = kb.get_all_documents()
            if documents:
                st.subheader(f"全部文档 ({len(documents)} 个)")
                filter_keyword = st.text_input("关键词筛选")
                filtered_docs = [d for d in documents if
                                 filter_keyword.lower() in d['content'].lower()] if filter_keyword else documents
                for doc in filtered_docs:
                    with st.container():
                        st.markdown(f"**文档ID:** `{doc['id'][:8]}...`")
                        st.write(doc['preview'])
                        if st.button(f"🗑️ 删除 {doc['id'][:8]}", key=f"del_doc_{doc['id']}"):
                            kb.delete_document(doc['id'])
                            st.rerun()
                        st.divider()
                # 导出功能
                if st.button("导出知识库(JSON)"):
                    data = {'kb_name': st.session_state.current_kb, 'documents': documents}
                    st.download_button("下载JSON", json.dumps(data, ensure_ascii=False),
                                       file_name=f"{st.session_state.current_kb}.json", mime="application/json")

        with tab1_4:
            stats = kb.get_stats()
            col1, col2, col3, col4 = st.columns(4)
            with col1: st.markdown(f'<div class="stat-card"><h3>{stats["total_documents"]}</h3><p>总文档数</p></div>',
                                   unsafe_allow_html=True)
            with col2: st.markdown(f'<div class="stat-card"><h3>{stats["total_words"]:,}</h3><p>总字数</p></div>',
                                   unsafe_allow_html=True)
            with col3: st.markdown(
                f'<div class="stat-card"><h3>{stats["average_words_per_doc"]:.1f}</h3><p>平均字数</p></div>',
                unsafe_allow_html=True)
            with col4: st.markdown(
                f'<div class="stat-card"><h3>{stats["total_characters"]:,}</h3><p>总字符数</p></div>',
                unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ========== 选项卡2：智能问答页面（原智能体功能+知识库联动展示） ==========
    with tab2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        # 显示问答模式状态
        if st.session_state.use_knowledge_base_qa:
            st.success(f"✅ 当前模式：【知识库增强问答】- 基于「{st.session_state.current_kb}」知识库回答问题")
        else:
            st.info("ℹ️ 当前模式：【纯大模型问答】- 不使用知识库内容")

        # 显示对话历史
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.messages:
                if message["role"] == "user":
                    st.markdown(f'<div class="user-message"><strong>👤 您:</strong> {message["content"]}</div>',
                                unsafe_allow_html=True)
                elif message["role"] == "assistant":
                    # 展示回答+知识库来源
                    ans = message["content"]
                    st.markdown(f'<div class="assistant-message"><strong>🤖 DeepSeek:</strong> {ans["text"]}</div>',
                                unsafe_allow_html=True)
                    # 如果有知识库来源，展开显示
                    if ans["sources"] and len(ans["sources"]) > 0:
                        with st.expander("📚 查看本次回答的知识库参考来源", expanded=False):
                            for idx, src in enumerate(ans["sources"], 1):
                                st.markdown(f"""
                                <div class="knowledge-source">
                                    <strong>参考资料{idx}</strong> (相似度{src['score']:.2%})<br>
                                    {src['preview']}<br>
                                    <small>来源: {src['metadata'].get('source', '未知')}</small>
                                </div>
                                """, unsafe_allow_html=True)

        # 输入区域
        st.markdown("---")
        st.markdown("**💡 快捷提问示例:**")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.button("总结知识库", use_container_width=True, on_click=set_quick_question,
                      args=("总结一下当前知识库的核心内容",))
        with col2:
            st.button("专业问答", use_container_width=True, on_click=set_quick_question,
                      args=("基于知识库回答我的问题，要详细准确",))
        with col3:
            st.button("普通问答", use_container_width=True, on_click=set_quick_question, args=("讲一个技术相关的笑话",))

        # 输入框+发送按钮
        col1, col2 = st.columns([4, 1])
        with col1:
            user_input = st.text_area(
                "输入您的问题:",
                value=st.session_state.user_input if not st.session_state.clear_input else "",
                placeholder="请输入问题，智能体会结合知识库回答...",
                height=100,
                key="user_input",
                label_visibility="collapsed"
            )
            if user_input != st.session_state.user_input:
                st.session_state.user_input = user_input
                st.session_state.clear_input = False
        with col2:
            st.write("")
            st.write("")
            st.button("🚀 发送提问", use_container_width=True, type="primary", on_click=send_message_callback,
                      args=(user_input, model, temperature, max_tokens))
        st.markdown('</div>', unsafe_allow_html=True)


# ====================== 主函数入口 ======================
def main():
    initialize_all_session_state()
    model, temperature, max_tokens = render_sidebar()
    render_main_interface(model, temperature, max_tokens)


if __name__ == "__main__":
    main()
