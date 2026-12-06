"""final/cloud.py 시험: OpenAI 응답 처리·대체 경로·LLM 결과 검증 (네트워크·openai 패키지 없이).

클라이언트 자리에 같은 모양의 간단한 대역 객체를 넣는다.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_FINAL = Path(__file__).resolve().parents[1] / "final"
if str(_FINAL) not in sys.path:
    sys.path.append(str(_FINAL))

import cloud  # noqa: E402  (final/cloud.py)

AUDIO = np.zeros(16000, np.int16)


# ---------------- 대역 객체 ----------------
class FakeTranscriptions:
    def __init__(self, text=None, exc=None):
        self.text, self.exc, self.calls = text, exc, []

    def create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return SimpleNamespace(text=self.text)


class FakeResponses:
    def __init__(self, data=None, exc=None):
        self.data, self.exc, self.calls = data, exc, []

    def create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return SimpleNamespace(output_text=json.dumps(self.data, ensure_ascii=False))


def client(text=None, exc=None, data=None, llm_exc=None):
    return SimpleNamespace(
        audio=SimpleNamespace(transcriptions=FakeTranscriptions(text, exc)),
        responses=FakeResponses(data, llm_exc),
    )


class FakeLocal:
    engine = "vosk"
    load_seconds = 0.0

    def __init__(self, confirm="", text="왼쪽 막대 집어"):
        self.confirm, self.text, self.used = confirm, text, []

    def confirm_text(self, audio):
        self.used.append("confirm")
        return self.confirm

    def recognize(self, audio, expect="command"):
        self.used.append("recognize")
        return {"text": self.text, "mode": "vosk-grammar", "vosk_text": self.text}


# ---------------- 음성 인식 ----------------
def test_cloud_stt_sends_korean_and_keywords():
    c = client(text="오른쪽 거 두 번째 칸에 옮겨 줘.")
    r = cloud.CloudRecognizer(fallback=None, client=c, model="gpt-transcribe")
    res = r.recognize(AUDIO)
    assert res["text"] == "오른쪽 거 두 번째 칸에 옮겨 줘." and res["mode"] == "cloud"
    kw = c.audio.transcriptions.calls[0]
    assert kw["model"] == "gpt-transcribe"
    assert kw["extra_body"]["languages"] == ["ko"] and "막대" in kw["extra_body"]["keywords"]
    name, data, mime = kw["file"]
    assert name.endswith(".wav") and mime == "audio/wav" and data[:4] == b"RIFF"


def test_old_model_uses_single_language():
    c = client(text="왼쪽 막대 집어")
    cloud.CloudRecognizer(client=c, model="gpt-4o-mini-transcribe").recognize(AUDIO)
    kw = c.audio.transcriptions.calls[0]
    assert kw["language"] == "ko" and "extra_body" not in kw


def test_cloud_hallucination_dropped():
    r = cloud.CloudRecognizer(client=client(text="시청해 주셔서 감사합니다."))
    assert r.recognize(AUDIO)["text"] == ""


def test_network_error_falls_back_to_local():
    local = FakeLocal(text="왼쪽 막대 집어")
    r = cloud.CloudRecognizer(fallback=local, client=client(exc=TimeoutError("timed out")))
    res = r.recognize(AUDIO)
    assert res["text"] == "왼쪽 막대 집어" and res["mode"] == "fallback-vosk-grammar"
    assert "TimeoutError" in res["cloud_error"]


def test_confirm_uses_local_grammar_first_without_network():
    local = FakeLocal(confirm="실행")
    c = client(text="엉뚱한 말")
    res = cloud.CloudRecognizer(fallback=local, client=c).recognize(AUDIO, expect="confirm")
    assert res["text"] == "실행" and res["mode"] == "vosk-confirm"
    assert c.audio.transcriptions.calls == []  # 클라우드 호출 안 함


def test_no_client_and_no_local_gives_empty():
    r = cloud.CloudRecognizer(fallback=None, client=None)
    r.client = None
    assert r.recognize(AUDIO)["text"] == ""


# ---------------- LLM 결과 검증 ----------------
def base(**kw):
    d = dict(
        action="PICK",
        target_kind="none",
        target_value="none",
        dest_slot=0,
        dest_side="none",
        order="asc",
        reason="",
    )
    d.update(kw)
    return d


def test_to_intent_pick_position_slot():
    it, action, err = cloud.to_intent(
        base(target_kind="position", target_value="right", dest_slot=2)
    )
    assert action == "PICK" and not err
    assert it.target == ("position", "right") and it.dest_slot == 2 and it.dest_side is None


def test_to_intent_index_and_side():
    it, _, _ = cloud.to_intent(base(target_kind="index", target_value="3", dest_slot=1))
    assert it.target == ("index", 3) and it.dest_slot == 1 and it.dest_side is None
    it, _, _ = cloud.to_intent(base(target_kind="length", target_value="longest", dest_side="left"))
    assert it.dest_slot is None and it.dest_side == "left"


def test_rule_violations_become_unknown():
    """프롬프트 규칙 4~6 위반은 실행하지 않는다 (validate)."""
    bad = [
        base(target_kind="index", target_value="3", dest_slot=1, dest_side="left"),  # 규칙6
        base(action="SORT", order="asc", dest_slot=2),  # 규칙4
        base(action="HOME", order="desc"),  # 규칙5
        base(target_kind="none"),  # PICK인데 대상 없음
    ]
    for d in bad:
        it, action, err = cloud.to_intent(d)
        assert it is None and action == "UNKNOWN" and "규칙 위반" in err, d


def test_to_intent_rejects_mismatched_target():
    it, action, err = cloud.to_intent(base(target_kind="position", target_value="longest"))
    assert it is None and action == "UNKNOWN" and err


def test_to_intent_sort_home_confirm_unknown():
    assert cloud.to_intent(base(action="SORT", order="desc"))[0].order == "desc"
    assert cloud.to_intent(base(action="HOME"))[0].action == "HOME"
    assert cloud.to_intent(base(action="CONFIRM"))[:2] == (None, "CONFIRM")
    it, action, err = cloud.to_intent(base(action="UNKNOWN", reason="색깔은 지원 안 함"))
    assert it is None and action == "UNKNOWN" and "색깔" in err
    assert cloud.to_intent({"action": "FLY"})[1] == "UNKNOWN"


def test_llm_parser_request_and_result():
    data = base(target_kind="length", target_value="longest", dest_slot=2, reason="긴 막대")
    c = client(data=data)
    out = cloud.LlmIntentParser(client=c, model="test-model").parse("길쭉한 거 두 번째 자리에")
    assert out["action"] == "PICK" and out["intent"].target == ("length", "longest")
    kw = c.responses.calls[0]
    fmt = kw["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True
    assert kw["model"] == "test-model" and kw["input"] == "길쭉한 거 두 번째 자리에"


def test_llm_parser_network_error_marks_failed():
    out = cloud.LlmIntentParser(client=client(llm_exc=ConnectionError("down"))).parse("아무 말")
    assert out["intent"] is None and "ConnectionError" in out["error"]
    assert out["failed"] is True  # GUI가 규칙 파서로 대신하는 신호


def test_llm_parser_does_not_store_and_keeps_raw():
    data = base(action="HOME")
    c = client(data=data)
    out = cloud.LlmIntentParser(client=c, model="m").parse("원위치")
    assert c.responses.calls[0]["store"] is False
    assert out["raw"] == data and out["failed"] is False


def test_prompt_is_loaded_from_file():
    import config

    path = config.BASE_DIR / "prompts" / config.OPENAI_INTENT_PROMPT
    assert cloud.INSTRUCTIONS == path.read_text(encoding="utf-8").strip()
    assert "지원 범위" in cloud.INSTRUCTIONS  # v3 규칙 8


def test_schema_is_strict_compatible():
    s = cloud.INTENT_SCHEMA
    assert s["additionalProperties"] is False
    assert set(s["required"]) == set(s["properties"])


def test_negation_sentences_go_to_llm():
    import intent

    assert intent.needs_llm("왼쪽 거 말고 오른쪽 거 집어")
    assert intent.needs_llm("긴 막대 빼고 짧은 거")
    assert not intent.needs_llm("왼쪽 막대 집어")


def test_rules_misread_patterns_flagged():
    """규칙 파서가 PICK으로 잘못 읽던 문장 (34문장 비교에서 발견)."""
    import intent

    for t in [
        "오른쪽에서 두 번째 막대 집어",
        "오른쪽에서 세 번째 거 피원에",
        "왼쪽 거 4번 칸에 놔",
        "제일 긴 거 육번 칸에",
        "다섯 번째 막대 집어",
        "왼쪽 거 1번에 놓고 오른쪽 거 3번에 놔",
    ]:
        assert intent.needs_llm(t), t
    for t in ["네 번째 막대 3번 칸에", "제일짧은거 삼번자리에 놔", "막대 집어서 2번 칸에 놔"]:
        assert not intent.needs_llm(t), t


def _rule_action(text):
    """LLM 없이 GUI가 하는 처리: 위험 문장 거부 → 승인/취소 → 규칙 파서."""
    import intent

    if intent.needs_llm(text):
        return "REFUSED", None
    if intent.is_confirm(text):
        return "CONFIRM", None
    if intent.is_cancel(text):
        return "CANCEL", None
    r = intent.parse(text)
    return ("UNKNOWN", None) if r.error else (r.intent.action, r.intent)


def test_rules_fallback_never_executes_wrong_command():
    """인터넷이 끊겨 규칙만 쓸 때: 못 알아듣는 건 괜찮지만, 다른 명령을 실행하면 안 된다."""
    import llm_cases

    wrong = []
    for text, exp in llm_cases.CASES:
        action, it = _rule_action(text)
        if action in ("REFUSED", "UNKNOWN"):
            continue  # 실행 안 함 = 안전
        if action != exp["action"]:
            wrong.append((text, action, exp["action"]))
            continue
        if action == "PICK":
            kind, val = it.target
            got = {
                "target_kind": kind,
                "target_value": "none" if val is None else str(val),
                "dest_slot": it.dest_slot or 0,
                "dest_side": it.dest_side or "none",
            }
            diff = {k: (got[k], v) for k, v in exp.items() if k in got and got[k] != v}
            if diff:
                wrong.append((text, diff))
    assert wrong == []


def test_llm_cases_count():
    import llm_cases

    assert len(llm_cases.CASES) == 34
