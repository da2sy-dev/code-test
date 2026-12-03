import json
from pathlib import Path
from typing_extensions import TypedDict

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from llm import ModelError, generate_answer


ROOT = Path(__file__).resolve().parent
MOCK_RECORD = json.loads((ROOT / "checkup.json").read_text(encoding="utf-8"))
app = FastAPI(title="건강검진 도우미")


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    patient_id: str = Field(alias="patientId", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    question: str = Field(min_length=1, max_length=1000)


class CheckupState(TypedDict, total=False):
    patient_id: str
    question: str
    record: dict
    answer: str


@app.get("/")
async def home():
    return FileResponse(ROOT / "index.html")


@app.get("/api/health/{patientId}")
async def get_health(patientId: str):
    if patientId != "P001":
        raise HTTPException(404, "해당 환자의 검진 기록이 없습니다.")
    return MOCK_RECORD


async def load_record(state: CheckupState) -> dict:
    # 같은 앱의 Mock API를 호출한다. 서버 포트나 별도 프로세스에 의존하지 않는다.
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock") as client:
        response = await client.get(f"/api/health/{state['patient_id']}")
    if response.status_code == 404:
        raise HTTPException(404, "해당 환자의 검진 기록이 없습니다.")
    response.raise_for_status()
    return {"record": response.json()["data"]}


async def answer_question(state: CheckupState) -> dict:
    answer = await generate_answer(state["question"], state["record"])
    return {"answer": answer}


workflow = StateGraph(CheckupState)
workflow.add_node("load_record", load_record)
workflow.add_node("answer_question", answer_question)
workflow.add_edge(START, "load_record")
workflow.add_edge("load_record", "answer_question")
workflow.add_edge("answer_question", END)
assistant = workflow.compile()


@app.post("/api/ask")
async def ask(request: Question):
    try:
        result = await assistant.ainvoke({"patient_id": request.patient_id, "question": request.question})
    except ModelError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    return {"patientId": request.patient_id, "answer": result["answer"]}
