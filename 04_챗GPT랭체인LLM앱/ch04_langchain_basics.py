"""
챗GPT와 랭체인을 활용한 LLM 기반 AI 앱 개발 (위키북스) — 4장 랭체인 기초
강의 요소: Language models / Prompts / Output parsers(Pydantic) / Chains / Memory

【교재 → 2026 업데이트】
  - LangChain 0.1.14 → 1.x
  - LLMChain / SimpleSequentialChain → LCEL ( | 파이프라인 )
  - PydanticOutputParser는 1.x에서도 동일 사용 가능
  - ConversationBufferMemory → 메시지 리스트 직접 관리
"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field

llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0)

# 1. Output parser — PydanticOutputParser로 Python 객체 가져오기
print("=== 1. PydanticOutputParser ===")
class Movie(BaseModel):
    title: str = Field(description="영화 제목")
    year: int = Field(description="개봉 연도")

parser = PydanticOutputParser(pydantic_object=Movie)
prompt = ChatPromptTemplate.from_template(
    "다음 설명에 맞는 영화 1편.\n{format}\n설명: {desc}"
).partial(format=parser.get_format_instructions())
chain = prompt | llm | parser
movie = chain.invoke({"desc": "꿈 속으로 들어가는 크리스토퍼 놀란 SF"})
print(f"  {movie.title} ({movie.year})")

# 2. Chains — LCEL로 체인 연결 (요약 → 영어 번역)
print("\n=== 2. LCEL 체인 연결 (SimpleSequentialChain 대응) ===")
summarize = ChatPromptTemplate.from_template("{text}를 한 문장으로 요약.") | llm | StrOutputParser()
translate = ChatPromptTemplate.from_template("다음을 영어로: {text}") | llm | StrOutputParser()
pipe = summarize | RunnableLambda(lambda s: {"text": s}) | translate
print(pipe.invoke({"text": "랭체인은 LLM 앱 개발을 위한 컴포넌트와 체인을 제공하는 프레임워크다."}).strip()[:110])

# 3. Memory — 멀티턴 대화 (메시지 리스트)
print("\n=== 3. Memory 멀티턴 ===")
msgs = [SystemMessage(content="당신은 간결한 비서입니다.")]
for q in ["내 이름은 수미야.", "내 이름이 뭐라고 했지?"]:
    msgs.append(HumanMessage(content=q))
    r = llm.invoke(msgs); msgs.append(AIMessage(content=r.content))
    print(f"  Q:{q} → A:{r.content.strip()[:40]}")

print("\n✅ ch04 랭체인 기초 실습 완료")
