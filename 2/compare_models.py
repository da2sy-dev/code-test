"""동일한 검진 기록과 질문으로 LM Studio 모델의 실제 응답을 비교한다."""

import argparse
import json
import os
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app


QUESTIONS = (
    "최근 건강검진 결과는 어때요?",
    "콜레스테롤 수치가 어때요?",
    "직전 검진보다 공복혈당이 얼마나 떨어졌나요?",
    "제 허리둘레가 질환의심 기준에 해당하나요?",
    "제 당화혈색소 수치를 단위와 함께 알려 주세요.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", help="LM Studio 서버의 모델 ID")
    args = parser.parse_args()
    failures = 0
    with TestClient(app) as client:
        for model in args.models:
            with patch.dict(os.environ, {"LLM_PROVIDER": "lmstudio", "LLM_MODEL": model}):
                for question in QUESTIONS:
                    start = perf_counter()
                    response = client.post("/api/ask", json={"patientId": "P001", "question": question})
                    data = response.json()
                    answer = data.get("answer")
                    if not response.is_success or not isinstance(answer, str) or not answer.strip():
                        failures += 1
                    result = {
                        "model": model,
                        "question": question,
                        "seconds": round(perf_counter() - start, 2),
                        "status": response.status_code,
                        "result": data,
                    }
                    print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
