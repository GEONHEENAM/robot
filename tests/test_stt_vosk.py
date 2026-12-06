"""final/stt.py (Vosk 문법 정리, 지어낸 문장 걸러 내기) + intent 보강 시험. 모델 없이 대역 객체로.

final 폴더 모듈(config, intent)을 쓰므로 final을 sys.path 맨 뒤에 붙인다
(src 쪽에 같은 이름 모듈이 없어서 충돌하지 않음. vision은 src가 먼저 잡힌다).
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

_FINAL = Path(__file__).resolve().parents[1] / "final"
if str(_FINAL) not in sys.path:
    sys.path.append(str(_FINAL))

_spec = importlib.util.spec_from_file_location("final_stt", _FINAL / "stt.py")
stt = importlib.util.module_from_spec(_spec)
sys.modules["final_stt"] = stt
_spec.loader.exec_module(stt)

import intent  # noqa: E402  (final/intent.py, 위에서 경로 추가 후)


def test_hallucination_filter():
    assert stt.is_hallucination("시청해 주셔서 감사합니다.")
    assert stt.is_hallucination("감사합니다")
    assert not stt.is_hallucination("왼쪽 막대 집어 줘")
    assert not stt.is_hallucination("")


def test_vosk_grammar_drops_unknown_words_and_adds_unk():
    r = object.__new__(stt.SpeechRecognizer)
    vocab = {"왼쪽", "막대", "집어", "실행"}
    r.model = SimpleNamespace(find_word=lambda w: 0 if w in vocab else -1)
    r.missing_words = []
    phrases = json.loads(r._grammar(["왼쪽 막대 집어", "왼쪽 막대 잡아", "실행"]))
    assert phrases == ["왼쪽 막대 집어", "실행", "[unk]"]
    assert r.missing_words == ["잡아"]


def test_intent_numeric_slot_and_ordinal():
    p = intent.parse("오른쪽 거 2번째 칸에 옮겨 줘.").intent
    assert p.target == ("position", "right") and p.dest_slot == 2
    p = intent.parse("제일 긴 막대를 1번째 칸에 올려 줘").intent
    assert p.target == ("length", "longest") and p.dest_slot == 1
    p = intent.parse("2번째 막대 집어줘").intent
    assert p.target == ("index", 2)


def test_intent_confirm_with_leading_yes():
    assert intent.is_confirm("네, 실행해 주세요.")
    assert intent.is_confirm("좋아 실행해")
    assert not intent.is_confirm("네 왼쪽 막대 집어")
    assert intent.is_cancel("아니요")


def test_judge_cancel_and_confirm():
    assert stt._judge("취소해", "취소")
    assert not stt._judge("실행", "취소")
    assert stt._judge("네.", "네")
    assert stt._expect_of("취소") == "confirm" and stt._expect_of("왼쪽 막대 집어") == "command"


def test_engines_are_cloud_or_vosk_only():
    import config

    assert config.STT_ENGINE in ("cloud", "vosk")
    assert config.CLOUD_FALLBACK_ENGINE == "vosk"
    assert not hasattr(stt, "WhisperRecognizer")
