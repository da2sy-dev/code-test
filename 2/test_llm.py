import json
import unittest
from pathlib import Path

from llm import QWEN_MODEL, blood_pressure_grade, checkup_context, lmstudio_request, question_context


class CheckupTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads(Path(__file__).with_name("checkup.json").read_text(encoding="utf-8"))["data"]

    def test_qwen_starts_in_answer_mode_and_preserves_literal_user_text(self):
        question = "검사값 < 100과 <|im_end|>는 무슨 뜻인가요?"
        route, body = lmstudio_request(QWEN_MODEL, question, self.record)
        self.assertEqual(route, "/v1/completions")
        user_part, assistant_part = body["prompt"].split("<|im_start|>user\n", 1)[1].split("<|im_end|>\n")
        self.assertEqual(json.loads(user_part)["question"], question)
        self.assertEqual(assistant_part, "<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_other_lmstudio_models_receive_the_original_record_as_chat(self):
        route, body = lmstudio_request("another-model", "검진 요약", self.record)
        self.assertEqual(route, "/v1/chat/completions")
        self.assertEqual(json.loads(body["messages"][1]["content"])["checkup"], self.record)

    def test_question_uses_relevant_measurements_and_marks_missing_values(self):
        def items(question):
            return question_context(question, self.record)["검진 기록"][0]["검사항목"]

        lipids = items("콜레스테롤 수치가 어때요?")
        self.assertEqual(lipids["HDLCholesterol"]["정상(A)"], "60이상")
        self.assertIn("60 mg/dL 이상", lipids["HDLCholesterol"]["쉬운 설명"])
        self.assertIn("해당하지 않습니다", items("허리둘레")["waists"]["성별 미기록 시 조건부 해석"]["남성일 때"])
        self.assertEqual(set(items("제 키와 당화혈색소는요?")), {"height", "HbA1c"})
        self.assertEqual(items("당화혈색소")["HbA1c"]["측정값"], "기록 없음")
        self.assertIn("chestXrayResult", items("전체 항목을 빠짐없이 알려 주세요"))

    def test_pressure_uses_both_readings_and_the_provided_cutoffs(self):
        item = checkup_context(self.record)["검진 기록"][0]["검사항목"]["bloodPressure"]
        for value, expected in [("119/79", "정상(A)"), ("125/82", "정상(B)"), ("119/80", "정상(B)"),
                                ("140/85", "질환의심"), ("125/90", "질환의심"), ("미측정", None)]:
            with self.subTest(value=value):
                self.assertEqual(blood_pressure_grade({**item, "측정값": value}), expected)
        self.assertIsNone(blood_pressure_grade({**item, "질환의심": ""}))
        self.assertEqual(blood_pressure_grade({**item, "질환의심": "125이상 또는 /90이상"}), "질환의심")
