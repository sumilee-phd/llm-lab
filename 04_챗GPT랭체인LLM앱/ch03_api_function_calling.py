"""
챗GPT와 랭체인을 활용한 LLM 기반 AI 앱 개발 (위키북스) — 3장 ChatGPT API & Function calling
강의 요소: Chat Completions API·스트리밍·토큰 / Function calling으로 구조화 JSON 생성

【교재 → 2026 업데이트】
  - openai.ChatCompletion.create → ChatGoogleGenerativeAI.invoke/stream
  - OpenAI function_calling(JSON) → LangChain with_structured_output(Pydantic)
    : Gemini도 tool/function calling을 지원하므로 동일 개념을 더 안전하게 구현
"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0)

# 1. 기본 호출 + 스트리밍 (Chat Completions API 대응)
print("=== 1. 기본 호출 ===")
print(llm.invoke([HumanMessage(content="LLM 앱 개발을 한 문장으로 정의해줘.")]).content.strip()[:90])

print("\n=== 2. 스트리밍 ===")
for chunk in llm.stream([HumanMessage(content="랭체인의 장점 2가지만 짧게.")]):
    print(chunk.content, end="", flush=True)
print()

# 3. Function calling → 구조화 JSON (교재의 'function_call로 JSON 생성' 대응)
print("\n=== 3. Function calling = 구조화 출력 (Pydantic) ===")
class Recipe(BaseModel):
    """요리 레시피 구조"""
    dish: str = Field(description="요리 이름")
    ingredients: list[str] = Field(description="재료 목록")
    steps: list[str] = Field(description="조리 순서")

structured_llm = llm.with_structured_output(Recipe)
result = structured_llm.invoke("계란과 밥으로 만들 수 있는 간단한 요리 레시피를 알려줘")
print("dish:", result.dish)
print("ingredients:", result.ingredients)
print("steps:", result.steps[:2], "...")
print("타입:", type(result).__name__, "(파싱 없이 객체로 수신)")

print("\n✅ ch03 ChatGPT API & Function calling 실습 완료")
