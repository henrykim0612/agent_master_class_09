from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

import sqlite3

load_dotenv()
model = ChatOpenAI(model="gpt-5-nano", temperature=0)

# 데이터베이스 연결 및 SqliteSaver 초기화
conn = sqlite3.connect("memory.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

# 요약 미들웨어 설정
summarization_mw = SummarizationMiddleware(
    model=model,
    trigger=[('tokens', 500)],
    keep=('messages', 5)
)

agent = create_agent(
    model=model,
    checkpointer=checkpointer,
    middleware=[summarization_mw],
)

# 사용자 설정
user_id = "user_summary"
config = {"configurable": {"thread_id": user_id}}

# 연속 질문 리스트
queries = [
    "AI의 역사에 대해 간략히 설명해줘",
    "머신러닝과 딥러닝의 차이점은 뭐야?",
    "트랜스포머 모델의 핵심 원리가 뭐지?",
    "컨테이너화 기술에 대해 설명해줘",
    "마이크로서비스 아키텍처의 특징은 뭐지?",
    "피지컬AI가 뭐야?",
    "석유는 어떻게 만들어져?",
    "한국은 어떤 나라야?",
    "도널드 트럼프는 어떤 인물이야?",
    "지금까지 우리가 무슨 이야기를 했는지 요약해줄래?"
]

# 모든 질문에 대해서
for index, query in enumerate(queries, 1):
    print(f"\n[{index}] 사용자: {query}")

    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        config,
        stream_mode="values"
    ):
        # 각 chunk는 해당 시점의 전체 state를 포함
        messages = chunk["messages"]
        print(f"메시지 개수: {len(messages)}")