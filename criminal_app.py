import json
import os
from pathlib import Path
import re

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
import streamlit as st
import torch


# ==================================================
# 1. PAGE CONFIGURATION & PATHS
# ==================================================

st.set_page_config(
    page_title="Indian Criminal Laws AI Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

QDRANT_PATH = BASE_DIR / "Data" / "qdrant_db"
MAPPINGS_PATH = BASE_DIR / "Data" / "processed" / "section_mappings.json"
IMAGE_PATH = BASE_DIR / "assets" / "criminal_laws_banner.png"

COLLECTION_NAME = "indian_criminal_laws_hybrid"


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown(
    """
<style>
.main-title {
    text-align: center;
    color: #17336f;
    font-size: 35px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
    margin-bottom: 25px;
}

.law-card {
    background-color: #f1f5f9;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #dbeafe;
    min-height: 125px;
}

.law-icon {
    font-size: 30px;
}

.law-title {
    color: #17336f;
    font-size: 16px;
    font-weight: 700;
    margin-top: 8px;
}

.law-sub {
    color: #475569;
    font-size: 13px;
    margin-top: 4px;
}

.mapping-box {
    background-color: #eff6ff;
    border-left: 4px solid #1d4ed8;
    padding: 12px 16px;
    border-radius: 6px;
    margin-bottom: 12px;
    font-size: 14px;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}
</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# 3. HEADER AND BANNER
# ==================================================

if IMAGE_PATH.exists():
  st.image(str(IMAGE_PATH), use_container_width=True)
else:
  st.markdown(
      '<div class="main-title">⚖️ Indian Criminal Laws AI Assistant</div>',
      unsafe_allow_html=True,
  )

st.markdown(
    '<div class="subtitle">'
    "Grounded RAG Assistant for Bharatiya Nyaya Sanhita (BNS), "
    "Bharatiya Nagarik Suraksha Sanhita (BNSS) & Bharatiya Sakshya Adhiniyam"
    " (BSA), 2023"
    "</div>",
    unsafe_allow_html=True,
)


# ==================================================
# 4. SESSION STATE
# ==================================================

if "messages" not in st.session_state:
  st.session_state.messages = []

if "pending_question" not in st.session_state:
  st.session_state.pending_question = None


def clear_chat():
  st.session_state.messages = []
  st.session_state.pending_question = None


# ==================================================
# 5. SIDEBAR CONFIGURATION
# ==================================================

with st.sidebar:
  st.header("⚙️ Assistant Settings")

  st.subheader("🔑 Gemini Configuration")
  gemini_key = os.getenv("GEMINI_API_KEY", "")

  if gemini_key:
    st.success("✅ Gemini API Key Loaded")
  else:
    gemini_key = st.text_input("Enter Gemini API Key", type="password")

  if gemini_key:
    os.environ["GEMINI_API_KEY"] = gemini_key

  st.divider()

  st.subheader("🔍 Retrieval Settings")
  top_k_per_query = st.slider(
      "Chunks retrieved per sub-query",
      min_value=2,
      max_value=8,
      value=4,
  )

  use_multi_query = st.checkbox(
      "Enable Cross-Act Query Decomposition",
      value=True,
      help=(
          "Splits multi-Act questions into standalone statutory queries before"
          " hybrid search."
      ),
  )

  show_sources = st.checkbox(
      "Show deterministic mappings & source passages",
      value=True,
  )

  st.divider()

  st.subheader("💬 Chat Management")
  st.button(
      "🗑️ Clear Chat History",
      on_click=clear_chat,
      use_container_width=True,
  )

  st.divider()
  st.caption(
      "Powered by BGE-M3 + BM25 Hybrid | Qdrant | LangChain | Gemini 3.5"
      " Flash-Lite"
  )


if not gemini_key:
  st.warning(
      "Please add GEMINI_API_KEY to your .env file or enter it in the sidebar."
  )
  st.stop()


# ==================================================
# 6. LOAD DETERMINISTIC MAPPINGS & QDRANT HYBRID DB
# ==================================================


@st.cache_resource(show_spinner="Loading deterministic section mappings...")
def load_section_mappings() -> dict:
  if not MAPPINGS_PATH.exists():
    raise FileNotFoundError(
        f"section_mappings.json not found at: {MAPPINGS_PATH}"
    )
  return json.loads(MAPPINGS_PATH.read_text(encoding="utf-8"))


@st.cache_resource(
    show_spinner="Loading BAAI/bge-m3, BM25 & local Qdrant Hybrid DB..."
)
def load_vector_store():
  if not QDRANT_PATH.exists():
    raise FileNotFoundError(f"Qdrant database not found at: {QDRANT_PATH}")

  device = "cuda" if torch.cuda.is_available() else "cpu"
  model_kwargs = {"device": device}
  if device == "cuda":
    model_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

  embeddings = HuggingFaceEmbeddings(
      model_name="BAAI/bge-m3",
      model_kwargs=model_kwargs,
      encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
  )

  sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

  client = QdrantClient(path=str(QDRANT_PATH), read_only=True)

  collections = [c.name for c in client.get_collections().collections]
  if COLLECTION_NAME not in collections:
    raise ValueError(
        f"Collection '{COLLECTION_NAME}' not found in {QDRANT_PATH}."
    )

  vector_store = QdrantVectorStore(
      client=client,
      collection_name=COLLECTION_NAME,
      embedding=embeddings,
      sparse_embedding=sparse_embeddings,
      retrieval_mode=RetrievalMode.HYBRID,
      vector_name="dense",
      sparse_vector_name="sparse",
  )

  return vector_store, client


try:
  SECTION_MAPPINGS = load_section_mappings()
  vector_store, qdrant_client = load_vector_store()
  st.sidebar.success("✅ Hybrid Qdrant & Mappings Loaded")
except Exception as e:
  st.error(f"Initialization Error: {e}")
  st.stop()


# ==================================================
# 7. GEMINI MODEL & STRUCTURED QUERY PLANNER
# ==================================================


class SubQueries(BaseModel):
  queries: list[str] = Field(
      description=(
          "2 to 4 standalone legal search queries separating distinct Acts"
          " (BNS 2023, BNSS 2023, BSA 2023) and legal issues using formal"
          " Indian statutory terminology."
      )
  )


@st.cache_resource
def load_llm():
  llm_instance = init_chat_model("google_genai:gemini-3.5-flash-lite")
  planner_instance = llm_instance.with_structured_output(SubQueries)
  return llm_instance, planner_instance


try:
  llm, query_planner = load_llm()
except Exception as e:
  st.error(f"Gemini Initialization Error: {e}")
  st.stop()


# ==================================================
# 8. DETERMINISTIC RESOLVER & HYBRID RETRIEVER
# ==================================================


def resolve_sections(query: str) -> tuple[str, list[tuple[str, str]]]:
  """
    Resolves legacy sections (IPC/CrPC/IEA -> BNS/BNSS/BSA) AND detects explicit
    2023 Act section citations so exact Bare_Act chunks are fetched deterministically.
    """
  legacy_patterns = [
      (
          r"\b(?:IPC|Indian Penal"
          r" Code)\s*(?:Section|Sec\.?|s\.?)?\s*(\d+[A-Z]?)\b",
          "IPC_to_BNS",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)\s*(?:of\s+(?:the\s+)?)?(?:IPC|Indian"
          r" Penal Code)\b",
          "IPC_to_BNS",
      ),
      (
          r"\b(?:CrPC|Cr\.P\.C\.?|Code of Criminal"
          r" Procedure)\s*(?:Section|Sec\.?|s\.?)?\s*(\d+[A-Z]?)\b",
          "CrPC_to_BNSS",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)\s*(?:of\s+(?:the\s+)?)?(?:CrPC|Cr\.P\.C\.?)\b",
          "CrPC_to_BNSS",
      ),
      (
          r"\b(?:IEA|Evidence Act|Indian Evidence"
          r" Act)\s*(?:Section|Sec\.?|s\.?)?\s*(\d+[A-Z]?)\b",
          "IEA_to_BSA",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)\s*(?:of\s+(?:the\s+)?)?(?:IEA|Evidence"
          r" Act|Indian Evidence Act)\b",
          "IEA_to_BSA",
      ),
  ]

  # Require 'Section/Sec/s.' keyword so year '2023' is never mistaken for a section number
  direct_2023_patterns = [
      (
          r"\b(?:BNS|Bharatiya Nyaya"
          r" Sanhita)(?:\s*,?\s*2023)?\s*(?:Section|Sec\.?|s\.?)\s*(\d+)\b",
          "BNS 2023",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+)\s*(?:of\s+(?:the\s+)?)?(?:BNS|Bharatiya"
          r" Nyaya Sanhita)\b",
          "BNS 2023",
      ),
      (
          r"\b(?:BNSS|Bharatiya Nagarik Suraksha"
          r" Sanhita)(?:\s*,?\s*2023)?\s*(?:Section|Sec\.?|s\.?)\s*(\d+)\b",
          "BNSS 2023",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+)\s*(?:of\s+(?:the\s+)?)?(?:BNSS|Bharatiya"
          r" Nagarik Suraksha Sanhita)\b",
          "BNSS 2023",
      ),
      (
          r"\b(?:BSA|Bharatiya Sakshya"
          r" Adhiniyam)(?:\s*,?\s*2023)?\s*(?:Section|Sec\.?|s\.?)\s*(\d+)\b",
          "BSA 2023",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+)\s*(?:of\s+(?:the\s+)?)?(?:BSA|Bharatiya"
          r" Sakshya Adhiniyam)\b",
          "BSA 2023",
      ),
  ]

  found_notes = []
  target_2023_sections = []
  seen_legacy = set()

  for pattern, map_key in legacy_patterns:
    for match in re.finditer(pattern, query, flags=re.IGNORECASE):
      sec_num = match.group(1).upper()
      raw_entry = SECTION_MAPPINGS.get(map_key, {}).get(sec_num)
      if not raw_entry or (map_key, sec_num) in seen_legacy:
        continue
      seen_legacy.add((map_key, sec_num))

      entries = raw_entry if isinstance(raw_entry, list) else [raw_entry]
      for item in entries:
        if isinstance(item, dict):
          new_act = item.get("new_act", "")
          new_sec = item.get("new_section", "")
          found_notes.append(
              f"- **{item.get('old_act', '')} Section"
              f" {item.get('old_section', sec_num)}** ({item.get('old_title', '')})"
              f" → **{new_act} Section {new_sec}**"
              f" ({item.get('new_title', '')})"
          )
          base_sec = re.match(r"^(\d+)", str(new_sec))
          if base_sec and new_act in {"BNS 2023", "BNSS 2023", "BSA 2023"}:
            target_2023_sections.append((new_act, base_sec.group(1)))

  for pattern, act_label in direct_2023_patterns:
    for match in re.finditer(pattern, query, flags=re.IGNORECASE):
      sec_num = match.group(1)
      if (act_label, sec_num) not in target_2023_sections:
        target_2023_sections.append((act_label, sec_num))

  mapping_str = "\n".join(found_notes) if found_notes else ""
  return mapping_str, list(dict.fromkeys(target_2023_sections))


def fetch_exact_bare_act_sections(
    targets: list[tuple[str, str]]
) -> list[Document]:
  exact_docs = []
  for act_label, sec_num in targets:
    q_filter = Filter(
        must=[
            FieldCondition(
                key="metadata.act", match=MatchValue(value=act_label)
            ),
            FieldCondition(
                key="metadata.doc_type", match=MatchValue(value="Bare_Act")
            ),
            FieldCondition(
                key="metadata.section", match=MatchValue(value=str(sec_num))
            ),
        ]
    )
    points, _ = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=q_filter,
        limit=5,
        with_payload=True,
        with_vectors=False,
    )
    for pt in points:
      payload = pt.payload or {}
      exact_docs.append(
          Document(
              page_content=payload.get("page_content", ""),
              metadata=payload.get("metadata", {}),
          )
      )
  return exact_docs


def retrieve_legal_context(
    question: str, k_per_query: int, decompose: bool
) -> tuple[str, list[Document]]:
  mapping_note, target_sections = resolve_sections(question)

  seen_keys = set()
  combined_docs = []

  def add_unique(docs: list[Document]):
    for doc in docs:
      meta = doc.metadata
      key = (
          meta.get("act"),
          meta.get("doc_type"),
          meta.get("section"),
          meta.get("title"),
      )
      if key not in seen_keys:
        seen_keys.add(key)
        combined_docs.append(doc)

  # 1. Exact deterministic section matches first
  add_unique(fetch_exact_bare_act_sections(target_sections))

  # 2. Multi-query decomposition OR direct hybrid search
  if decompose:
    try:
      plan = query_planner.invoke(
          "Decompose this Indian criminal law question into 2 to 4 focused"
          " standalone search queries, separating distinct Acts (BNS 2023,"
          " BNSS 2023, BSA 2023) and legal issues. Translate everyday terms"
          " into statutory legal terms (e.g., 'email records' ->"
          " 'admissibility of electronic records certificate', 'FIR' ->"
          " 'information in cognizable cases').\n\n"
          f"User Question: {question}\n"
          f"Resolved Mappings: {mapping_note or 'None'}"
      )
      queries = plan.queries or [question]
    except Exception:
      queries = [question]
  else:
    queries = [f"{question}\n{mapping_note}".strip()]

  for sub_q in queries:
    add_unique(vector_store.similarity_search(sub_q, k=k_per_query))

  return mapping_note, combined_docs


def format_docs(docs: list[Document]) -> str:
  formatted = []
  for idx, doc in enumerate(docs, start=1):
    meta = doc.metadata
    header = (
        f"[Doc {idx} | Act: {meta.get('act')} | Type: {meta.get('doc_type')} | "
        f"{meta.get('chapter')} | Section {meta.get('section')}:"
        f" {meta.get('title')}]"
    )
    formatted.append(f"{header}\n{doc.page_content}")
  return "\n\n---\n\n".join(formatted)


# ==================================================
# 9. PROMPT TEMPLATE & GENERATION CHAIN
# ==================================================

prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert legal assistant for Indian Criminal Laws:
        Bharatiya Nyaya Sanhita, 2023 (BNS), Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS),
        and Bharatiya Sakshya Adhiniyam, 2023 (BSA).

        Answer the user's question strictly using ONLY the provided Deterministic Section Mappings
        and Retrieved Statutory Context.

        STRICT CITATION RULES:
        1. Every legal claim, punishment, or procedural rule MUST include an inline citation in the
           format [Act Name, Section X] (e.g., [BNS 2023, Section 318(4)] or [BSA 2023, Section 63(4)]).
        2. If BPR&D Handbook commentary is used, cite it explicitly as [BPR&D BNS Handbook, Section X]
           and keep it distinct from bare statutory text.
        3. End every response with a 'Sources Cited' bullet list enumerating the exact Act, Chapter,
           Section number, and Section title of the retrieved chunks used.
        4. If any specific sub-question is not answered in the provided context, state for that point:
           "I could not find that information in the provided statutory documents."
        5. Explain legal concepts clearly with structured bullet points. This assistant provides
           general statutory information and is not a substitute for professional legal advice.
        """,
    ),
    (
        "human",
        """
        Verified Legacy-to-2023 Section Mappings:
        {deterministic_mapping}

        Retrieved Statutory & Commentary Context:
        {context}

        User Question:
        {question}
        """,
    ),
])

answer_chain = prompt_template | llm | StrOutputParser()


# ==================================================
# 10. THREE NEW CRIMINAL LAWS OVERVIEW CARDS
# ==================================================

st.subheader("📚 The Three New Indian Criminal Laws (Effective July 1, 2024)")

laws = [
    (
        "⚖️",
        "Bharatiya Nyaya Sanhita (BNS), 2023",
        "Replaces IPC, 1860 • 358 Sections • Substantive Offences & Punishments",
    ),
    (
        "🚓",
        "Bharatiya Nagarik Suraksha Sanhita (BNSS), 2023",
        "Replaces CrPC, 1973 • 531 Sections • FIR, Arrest, Investigation & Trial",
    ),
    (
        "💻",
        "Bharatiya Sakshya Adhiniyam (BSA), 2023",
        "Replaces Indian Evidence Act, 1872 • 170 Sections • Digital &"
        " Electronic Evidence",
    ),
]

columns = st.columns(3)
for col, (icon, title, subtitle) in zip(columns, laws):
  with col:
    st.markdown(
        f"""
            <div class="law-card">
                <div class="law-icon">{icon}</div>
                <div class="law-title">{title}</div>
                <div class="law-sub">{subtitle}</div>
            </div>
            """,
        unsafe_allow_html=True,
    )

st.divider()


# ==================================================
# 11. APPLICATION TABS
# ==================================================

chat_tab, mapping_tab, about_tab = st.tabs([
    "💬 Ask Criminal Law Assistant",
    "🔄 Legacy Section Lookup (IPC / CrPC / IEA)",
    "📖 About the 2023 Criminal Laws",
])


# ==================================================
# 12. CHAT APPLICATION
# ==================================================

with chat_tab:
  st.subheader("💬 Ask Your Criminal Law Question")
  st.write(
      "Query substantive offences (BNS), police & court procedures (BNSS), "
      "electronic evidence rules (BSA), or legacy IPC/CrPC/IEA sections."
  )

  st.markdown("**⚡ Try these sample questions:**")

  sample_questions = [
      (
          "Which section replaced IPC Section 420 under BNS 2023, what is its"
          " punishment, and what certificate makes email records admissible"
          " under BSA 2023?"
      ),
      (
          "What are the rules for Zero FIR and e-FIR under BNSS 2023, and can a"
          " woman be arrested after sunset?"
      ),
      "What is the new offence of Snatching and its punishment under BNS 2023?",
      (
          "Which section replaced Section 65B of the Indian Evidence Act, and"
          " what are the requirements for the certificate?"
      ),
  ]

  sample_columns = st.columns(2)
  for index, question in enumerate(sample_questions):
    with sample_columns[index % 2]:
      if st.button(
          question,
          key=f"sample_{index}",
          use_container_width=True,
      ):
        st.session_state.pending_question = question
        st.rerun()

  st.divider()

  # Display previous messages
  for message in st.session_state.messages:
    with st.chat_message(message["role"]):
      st.markdown(message["content"])

  # Chat input
  user_query = st.chat_input(
      "Ask about BNS, BNSS, BSA, or legacy IPC/CrPC/IEA sections..."
  )

  if st.session_state.pending_question:
    user_query = st.session_state.pending_question
    st.session_state.pending_question = None

  if user_query:
    st.session_state.messages.append({
        "role": "user",
        "content": user_query,
    })

    with st.chat_message("user"):
      st.markdown(user_query)

    with st.chat_message("assistant"):
      with st.spinner(
          "🔎 Resolving sections, searching statutes & generating grounded"
          " answer..."
      ):
        try:
          # STEP 1: Deterministic resolution + Hybrid Multi-Query Retrieval
          mapping_note, retrieved_docs = retrieve_legal_context(
              user_query,
              k_per_query=top_k_per_query,
              decompose=use_multi_query,
          )

          # STEP 2: Show deterministic mapping banner if legacy sections were detected
          if show_sources and mapping_note:
            st.markdown(
                '<div class="mapping-box"><strong>🔄 Deterministic Legacy'
                f" Section Mapping:</strong><br>{mapping_note}</div>",
                unsafe_allow_html=True,
            )

          # STEP 3: Generate grounded answer
          if not retrieved_docs:
            answer = (
                "I could not find that information in the provided statutory"
                " documents."
            )
          else:
            context = format_docs(retrieved_docs)
            answer = answer_chain.invoke({
                "deterministic_mapping": (
                    mapping_note or "No legacy IPC/CrPC/IEA section referenced."
                ),
                "context": context,
                "question": user_query,
            })

          # STEP 4: Display answer
          st.markdown(answer)

          # STEP 5: Display retrieved statutory chunks
          if show_sources and retrieved_docs:
            with st.expander(
                f"🔍 View Retrieved Statutory Chunks ({len(retrieved_docs)}"
                " sections)"
            ):
              for index, doc in enumerate(retrieved_docs, start=1):
                meta = doc.metadata
                act = meta.get("act", "Unknown Act")
                doc_type = meta.get("doc_type", "Bare_Act")
                chapter = meta.get("chapter", "")
                section = meta.get("section", "")
                title = meta.get("title", "")

                st.markdown(f"**[{index}] {act} — Section {section}: {title}**")
                st.caption(f"Source Type: {doc_type} | {chapter}")
                st.write(
                    doc.page_content[:900]
                    + ("..." if len(doc.page_content) > 900 else "")
                )
                st.divider()

        except Exception as e:
          answer = "Something went wrong while processing your question."
          st.error(f"Error: {e}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
    })


# ==================================================
# 13. DETERMINISTIC LEGACY SECTION LOOKUP TAB
# ==================================================

with mapping_tab:
  st.subheader("🔄 Instant Legacy-to-2023 Section Converter")
  st.write(
      "Look up exact corresponding sections directly from `section_mappings.json`"
      " (100% deterministic, zero LLM guesswork)."
  )

  col1, col2 = st.columns([1, 2])
  with col1:
    act_choice = st.selectbox(
        "Select Legacy Act",
        options=[
            ("IPC 1860 → BNS 2023", "IPC_to_BNS"),
            ("CrPC 1973 → BNSS 2023", "CrPC_to_BNSS"),
            ("Indian Evidence Act 1872 → BSA 2023", "IEA_to_BSA"),
        ],
        format_func=lambda x: x[0],
    )
  with col2:
    sec_input = (
        st.text_input(
            "Enter Old Section Number (e.g., 420, 302, 154, 438, 65B)",
            value="420",
        )
        .strip()
        .upper()
    )

  if sec_input:
    map_key = act_choice[1]
    results = SECTION_MAPPINGS.get(map_key, {}).get(sec_input)
    if results:
      for entry in results:
        st.success(
            f"**{entry['old_act']} Section {entry['old_section']}** "
            f"({entry['old_title']})  ➡️  "
            f"**{entry['new_act']} Section {entry['new_section']}** "
            f"({entry['new_title']})"
        )
    else:
      st.warning(
          f"Section `{sec_input}` was not found in `{act_choice[0]}`. "
          "Check if the section number has a letter suffix (e.g., `65B`, `498A`)."
      )


# ==================================================
# 14. ABOUT THE 2023 CRIMINAL LAWS TAB
# ==================================================

with about_tab:
  st.subheader("Understanding India's Three New Criminal Laws")

  law_details = [
      (
          "⚖️ Bharatiya Nyaya Sanhita (BNS), 2023 (Replaces IPC, 1860)",
          "Streamlines substantive criminal law from 511 sections in IPC to 358"
          " sections. Introduces new offences such as Snatching (Section 304),"
          " Mob Lynching (Section 103(2)), Organized Crime (Section 111), and"
          " Community Service as a formal punishment.",
      ),
      (
          "🚓 Bharatiya Nagarik Suraksha Sanhita (BNSS), 2023 (Replaces CrPC,"
          " 1973)",
          "Modernizes criminal procedure across 531 sections, mandating Zero FIR"
          " and electronic FIR (e-FIR) registration (Section 173), mandatory"
          " audio-video recording of searches and seizures (Section 105), and"
          " strict timelines for investigation, framing of charges, and"
          " judgment delivery.",
      ),
      (
          "💻 Bharatiya Sakshya Adhiniyam (BSA), 2023 (Replaces Indian Evidence"
          " Act, 1872)",
          "Updates evidentiary rules across 170 sections, elevating electronic"
          " and digital records (emails, server logs, messages, location data)"
          " to primary evidence (Section 61) and prescribing the statutory"
          " admissibility certificate in Section 63(4) and the Schedule.",
      ),
      (
          "📘 BPR&D Comparative Handbook Commentary",
          "Includes comparative section-by-section commentary from the Bureau"
          " of Police Research & Development (BPR&D) highlighting additions,"
          " deletions, and procedural shifts between the old and new codes.",
      ),
  ]

  for title, description in law_details:
    with st.expander(title):
      st.write(description)

  st.info(
      "Architecture: Hybrid Dense (BAAI/bge-m3) + Sparse (Qdrant/bm25)"
      " retrieval + Deterministic Section Mapping + Multi-Query Decomposition."
  )


# ==================================================
# 15. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        ⚖️ Indian Criminal Laws AI Assistant (BNS, BNSS & BSA 2023)
        <br>
        Built using Streamlit | LangChain | Qdrant Hybrid | BGE-M3 | Gemini
    </div>
    """,
    unsafe_allow_html=True,
)