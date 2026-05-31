"""
챗GPT와 랭체인을 활용한 LLM 기반 AI 앱 개발 (위키북스) — 5장 랭체인 활용
강의 요소: Data connection(RAG: 로더·임베딩·벡터스토어·RetrievalQA) / Agents(ReAct·OpenAI Functions)

【교재 → 2026 업데이트】
  - OpenAIEmbeddings → GoogleGenerativeAIEmbeddings (models/gemini-embedding-2)
  - RetrievalQA(Chain) → LCEL RAG 체인
  - OpenAI Functions Agent / initialize_agent → create_react_agent (tool calling)
  - (Ch7~8 Slack 앱·AWS 서버리스 배포는 클라우드 계정 필요 → 별도 안내, 핵심 실습 외)
"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-2"))


def msg_text(content) -> str:
    if isinstance(content, list):
        return " ".join(c.get("text", "") for c in content if isinstance(c, dict)).strip()
    return str(content)


# ── 1. Data connection (RAG) ──────────────────────────────────────────────
print("=== 1. RAG (Data connection → RetrievalQA 대응) ===")
DOCS = ["랭체인의 Data connection은 로더·분할·임베딩·벡터스토어·리트리버로 구성된다.",
        "RetrievalQA는 검색된 문서를 컨텍스트로 LLM 답변을 생성한다.",
        "에이전트는 ReAct로 추론하고 도구를 호출한다."]
retriever = Chroma.from_documents([Document(page_content=t) for t in DOCS],
                                  embedding=embeddings).as_retriever(search_kwargs={"k": 1})
rag = ({"context": retriever | (lambda ds: "\n".join(d.page_content for d in ds)),
        "question": RunnablePassthrough()}
       | ChatPromptTemplate.from_template("컨텍스트로만 답: {context}\n질문: {question}")
       | llm | StrOutputParser())
print("Q: RetrievalQA가 뭐야? →", rag.invoke("RetrievalQA가 뭐야?").strip()[:90])

# ── 2. Agents (ReAct / OpenAI Functions Agent → create_react_agent) ────────
print("\n=== 2. Agents (도구 호출) ===")
@tool
def char_count(text: str) -> str:
    """문자열의 글자 수를 셉니다."""
    return str(len(text))

@tool
def reverse(text: str) -> str:
    """문자열을 뒤집습니다."""
    return text[::-1]

agent = create_react_agent(llm, [char_count, reverse], prompt="도구를 사용하는 에이전트입니다.")
out = agent.invoke({"messages": [("human", "'LangChain'의 글자 수를 세고 뒤집어줘")]})
print(msg_text(out["messages"][-1].content)[:140])

print("\n✅ ch05 랭체인 활용(RAG·Agents) 실습 완료")
