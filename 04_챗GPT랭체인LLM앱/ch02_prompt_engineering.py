"""
챗GPT와 랭체인을 활용한 LLM 기반 AI 앱 개발 (위키북스) — 2장 프롬프트 엔지니어링
강의 요소: 프롬프트 구성요소(명령/입력 분리·문맥·출력형식) / zero-shot·few-shot·CoT

【교재 → 2026 업데이트】
  - OpenAI ChatCompletion → ChatGoogleGenerativeAI (gemini-2.5-flash)
  - 교재 주제(레시피 생성 AI 앱)를 LCEL 체인으로 구성
"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0)
parse = StrOutputParser()

# 1. 프롬프트 구성요소: 명령 + 입력 분리 + 출력 형식 지정 (레시피 생성)
print("=== 1. 구조화 프롬프트 (명령/입력/형식 분리) ===")
recipe = ChatPromptTemplate.from_messages([
    ("system", "당신은 요리 레시피 생성기입니다. 재료명을 받아 '제목/재료/조리순서' 형식으로만 답하세요."),
    ("human", "재료: {ingredient}"),
]) | llm | parse
print(recipe.invoke({"ingredient": "토마토, 계란"}).strip()[:160])

# 2. Zero-shot vs Few-shot
print("\n=== 2. Few-shot 분류 ===")
fs = ChatPromptTemplate.from_messages([
    ("system", "요리를 한식/양식/일식 중 하나로만 분류."),
    ("human", "김치찌개"), ("ai", "한식"),
    ("human", "파스타"), ("ai", "양식"),
    ("human", "{dish}"),
]) | llm | parse
print("초밥 →", fs.invoke({"dish": "초밥"}).strip()[:10])

# 3. Zero-shot Chain-of-Thought
print("\n=== 3. Zero-shot CoT ===")
cot = ChatPromptTemplate.from_template(
    "{q}\n단계별로 생각한 뒤 마지막 줄에 '정답: ...' 만 쓰세요."
) | llm | parse
print(cot.invoke({"q": "사과 12개를 4명이 나누면 1명당 몇 개?"}).strip()[-40:])

print("\n✅ ch02 프롬프트 엔지니어링 실습 완료")
