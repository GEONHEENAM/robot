"""final/stt.py 엔진 선택·지어낸 문장 걸러 내기·문법 정리 + intent 보강 시험.

실제 Vosk/Whisper 모델 없이, 모델 자리에 간단한 대역 객체를 넣어 흐름만 확인한다.
final 폴더 모듈(config, intent)을 쓰므로 final을 sys.path 맨 뒤에 붙인다
(src 쪽에 같은 이름 모듈이 없어서 충돌하지 않음. vision은 src가 먼저 잡힌다).
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_FINAL = Path(__file__).resolve().parents[1] / "final"
if str(_FINAL) not in sys.path:
    sys.path.append(str(_FINAL))

_spec = importlib.util.spec_from_file_location("final_stt", _FINAL / "stt.py")
stt = importlib.util.module_from_spec(_spec)
sys.modules["final_stt"] = stt
_spec.loader.exec_module(stt)

import intent  # noqa: E402  (final/intent.py, 위에서 경로 추가 후)

AUDIO = np.zeros(16000, np.int16)


# ---------------- 지어낸 문장 ----------------
def test_hallucination_filter():
    assert stt.is_hallucination("시청해 주셔서 감사합니다.")
    assert stt.is_hallucination("감사합니다")
    assert not stt.is_hallucination("왼쪽 막대 집어 줘")
    assert not stt.is_hallucination("")


# ---------------- Whisper 결과 처리 ----------------
def seg(text, no_speech=0.1, logprob=-0.3):
    return SimpleNamespace(text=text, no_speech_prob=no_speech, avg_logprob=logprob)


class FakeWhisperModel:
    def __init__(self, segments, reject_hotwords=False):
        self.segments = segments
        self.reject_hotwords = reject_hotwords
        self.calls = []

    def transcribe(self, audio, **kw):
        if self.reject_hotwords and "hotwords" in kw:
            raise TypeError("unexpected keyword argument 'hotwords'")
        self.calls.append(kw)
        return iter(self.segments), None


def make_whisper(model, hotwords="막대 집어"):
    w = object.__new__(stt.WhisperRecognizer)
    w.model = model
    w.beam_size = 1
    w.hotwords = hotwords
    w._hotwords_ok = True
    w.mode = "whisper-test"
    w.load_seconds = 0.0
    w.note = ""
    return w


def test_whisper_joins_segments_and_uses_korean_vad_hotwords():
    m = FakeWhisperModel([seg(" 오른쪽 거"), seg(" 두 번째 칸에 옮겨 줘.")])
    w = make_whisper(m)
    assert w.transcribe(AUDIO) == "오른쪽 거 두 번째 칸에 옮겨 줘."
    kw = m.calls[0]
    assert kw["language"] == "ko" and kw["vad_filter"] and kw["hotwords"] == "막대 집어"


def test_whisper_drops_silence_and_hallucination():
    w = make_whisper(FakeWhisperModel([seg("감사합니다.")]))
    assert w.transcribe(AUDIO) == ""
    w = make_whisper(FakeWhisperModel([seg("음", no_speech=0.9, logprob=-1.5)]))
    assert w.transcribe(AUDIO) == ""
    assert w.transcribe(np.zeros(0, np.int16)) == ""


def test_old_faster_whisper_without_hotwords_falls_back_to_prompt():
    m = FakeWhisperModel([seg("왼쪽 막대 집어")], reject_hotwords=True)
    w = make_whisper(m)
    assert w.transcribe(AUDIO) == "왼쪽 막대 집어"
    assert m.calls[-1].get("initial_prompt") == "막대 집어"
    assert w._hotwords_ok is False


# ---------------- hybrid 길 고르기 ----------------
class FakeVosk:
    def __init__(self, confirm="", command=""):
        self.confirm, self.command = confirm, command
        self.load_seconds, self.note = 0.0, ""
        self.used = []

    def confirm_text(self, audio):
        self.used.append("confirm")
        return self.confirm

    def recognize(self, audio, expect="command"):
        self.used.append("command")
        return {"text": self.command, "mode": "vosk-grammar"}


class FakeWhisper:
    def __init__(self, text):
        self.text, self.mode, self.load_seconds = text, "whisper-test", 0.0
        self.used = 0

    def transcribe(self, audio):
        self.used += 1
        return self.text


def test_hybrid_confirm_uses_vosk_grammar_first():
    v, w = FakeVosk(confirm="실행"), FakeWhisper("엉뚱한 말")
    res = stt.HybridRecognizer(v, w).recognize(AUDIO, expect="confirm")
    assert res["text"] == "실행" and res["mode"] == "vosk-confirm"
    assert w.used == 0  # 느린 Whisper는 안 돌림


def test_hybrid_confirm_unknown_goes_to_whisper():
    """승인 대기 중에 새 명령을 말한 경우: Vosk 짧은 대답 문법이 [unk] → Whisper."""
    v, w = FakeVosk(confirm=""), FakeWhisper("왼쪽 막대 집어 줘")
    res = stt.HybridRecognizer(v, w).recognize(AUDIO, expect="confirm")
    assert res["text"] == "왼쪽 막대 집어 줘" and res["mode"] == "whisper"


def test_hybrid_command_uses_whisper_then_vosk_fallback():
    v, w = FakeVosk(command="왼쪽 막대 집어"), FakeWhisper("오른쪽 막대 집어")
    res = stt.HybridRecognizer(v, w).recognize(AUDIO)
    assert res["text"] == "오른쪽 막대 집어" and "confirm" not in v.used
    v, w = FakeVosk(command="왼쪽 막대 집어"), FakeWhisper("")
    res = stt.HybridRecognizer(v, w).recognize(AUDIO)
    assert res["text"] == "왼쪽 막대 집어" and res["mode"] == "vosk-grammar"


# ---------------- Vosk 문법 정리 ----------------
def test_vosk_grammar_drops_unknown_words_and_adds_unk():
    r = object.__new__(stt.SpeechRecognizer)
    vocab = {"왼쪽", "막대", "집어", "실행"}
    r.model = SimpleNamespace(find_word=lambda w: 0 if w in vocab else -1)
    r.missing_words = []
    g = r._grammar(["왼쪽 막대 집어", "왼쪽 막대 잡아", "실행"])
    import json

    phrases = json.loads(g)
    assert phrases == ["왼쪽 막대 집어", "실행", "[unk]"]
    assert r.missing_words == ["잡아"]


# ---------------- intent 보강 (Whisper 표기) ----------------
def test_intent_numeric_slot_and_ordinal():
    p = intent.parse("오른쪽 거 2번째 칸에 옮겨 줘.").intent
    assert p.target == ("position", "right") and p.dest_slot == 2
    p = intent.parse("제일 긴 막대를 1번째 칸에 올려 줘").intent
    assert p.target == ("length", "longest") and p.dest_slot == 1
    p = intent.parse("2번째 막대 집어줘").intent
    assert p.target == ("index", 2)


def test_intent_confirm_with_leading_yes():
    assert intent.is_confirm("네, 실행해 주세요.")
    assert intent.is_confirm("실행해 주세요")
    assert not intent.is_confirm("네 왼쪽 막대 집어")
    assert intent.is_cancel("아니요")


def test_judge_cancel_and_confirm():
    assert stt._judge("취소해", "취소")
    assert not stt._judge("실행", "취소")
    assert stt._judge("네.", "네")
    assert stt._expect_of("취소") == "confirm" and stt._expect_of("왼쪽 막대 집어") == "command"
