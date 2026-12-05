"""
OpenAI 클라우드 연동 (8단계): 음성 인식 + LLM 명령 해석

1) CloudRecognizer  (config.STT_ENGINE = "cloud")
   녹음(16kHz int16) → wav → OpenAI 음성 인식(config.OPENAI_STT_MODEL, 기본 gpt-transcribe) → 글자
   - 승인 대기 중의 짧은 대답(네/실행/취소)은 먼저 로컬 Vosk 문법으로 확인 (빠르고 인터넷 불필요)
   - 인터넷·키·API 오류가 나면 로컬 엔진(config.CLOUD_FALLBACK_ENGINE)으로 대신 인식
2) LlmIntentParser  (config.LLM_INTENT = True, config.INTENT_ORDER)
   "llm_first"(기본): 명령 문장은 LLM(config.OPENAI_INTENT_MODEL)이 먼저 해석, 규칙 파서는
   인터넷이 끊겼을 때만 (규칙이 틀리기 쉬운 문장은 그때 거부).
   LLM은 정해진 JSON 형식(Structured Outputs)으로만 답하고, validate()/to_intent()가 필드 간
   규칙까지 다시 검사해서 Intent로 바꾼다. 규칙 위반이면 UNKNOWN → 실행 안 함.
   LLM이 로봇 명령을 직접 보내는 일은 없다 → 계획·승인 단계는 그대로.
   프롬프트(INSTRUCTIONS)는 34문장 테스트로 다듬은 v3 (llm_cases.py, python cloud.py --test)

API 키 (둘 중 하나. 코드나 GitHub에는 절대 넣지 말 것)
  - 윈도우 환경변수: setx OPENAI_API_KEY "sk-..."   (한 번 실행 후 터미널을 새로 열기)
  - final/.env 파일에 OPENAI_API_KEY=sk-...       (python-dotenv가 있을 때. .gitignore에 있음)
  키가 없으면 자동으로 로컬 엔진·규칙 파서만 쓴다.

단독 실행
  python cloud.py "오른쪽에 있는 길쭉한 거 두 번째 칸에 좀 놔 줘"   # LLM 해석만 시험
  python cloud.py --test 2                                           # 34문장 회귀 테스트 2회
"""

import io
import json
import os
import time
import wave

import config
import numpy as np

try:
    import openai
except Exception:  # 미설치
    openai = None

SAMPLE_RATE = 16000
STT_PROMPT = (
    "두산 협동로봇에게 테이블 위 막대를 집어 옮기라고 지시하는 짧은 한국어 명령입니다. "
    "예: 왼쪽 막대 집어, 긴 막대 두 번째 칸에 놔, 길이 순서대로 정렬해, 홈으로 가, 실행, 취소"
)
STT_KEYWORDS = [
    "막대",
    "집어",
    "잡아",
    "옮겨",
    "놔",
    "정렬",
    "왼쪽",
    "가운데",
    "오른쪽",
    "긴",
    "짧은",
    "번째",
    "칸",
    "홈",
    "실행",
    "취소",
]
# 이 모델들은 language(한 개) 대신 languages(목록)와 keywords를 쓴다
_LANGUAGES_MODELS = ("gpt-transcribe", "gpt-live-transcribe")


_ENV_LOADED = False


def _load_env():
    """final/.env 가 있으면 읽는다 (python-dotenv가 없으면 환경변수만)."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(config.BASE_DIR / ".env")


def api_ready():
    """(사용 가능, 안내 문구)"""
    _load_env()
    if openai is None:
        return False, "openai 미설치 → pip install openai"
    if not os.environ.get("OPENAI_API_KEY"):
        return False, 'OPENAI_API_KEY 없음 → setx OPENAI_API_KEY "sk-..." 후 터미널 새로 열기'
    return True, "사용 가능"


def make_client():
    ok, msg = api_ready()
    if not ok:
        raise RuntimeError(msg)
    return openai.OpenAI(timeout=config.OPENAI_TIMEOUT_S, max_retries=1)


def to_wav_bytes(audio):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(np.asarray(audio, np.int16).tobytes())
    return buf.getvalue()


def _local_confirm(local, audio):
    """로컬 Vosk 짧은 대답 문법 (SpeechRecognizer 또는 HybridRecognizer.vosk)."""
    for obj in (local, getattr(local, "vosk", None)):
        fn = getattr(obj, "confirm_text", None)
        if fn is not None:
            return fn(audio)
    return ""


# ============================================================
# 음성 인식
# ============================================================
class CloudRecognizer:
    engine = "cloud"

    def __init__(self, fallback=None, client=None, model=None):
        self.model = model or config.OPENAI_STT_MODEL
        self.fallback = fallback  # 로컬 인식기 (없을 수 있음)
        self.client = client
        self.note = ""
        self.load_seconds = getattr(fallback, "load_seconds", 0.0)
        local = getattr(fallback, "engine", "없음")
        self.mode = f"OpenAI {self.model} (실패 시 {local})"
        if self.client is None:
            try:
                self.client = make_client()
            except Exception as e:
                self.note = f"클라우드 못 씀 → 로컬만: {e}"

    def transcribe(self, audio):
        """→ 글자. 지어낸 문장은 빈 문자열. 네트워크·API 오류는 예외로 올린다."""
        from stt import is_hallucination

        kw = dict(
            model=self.model,
            file=("speech.wav", to_wav_bytes(audio), "audio/wav"),
            prompt=STT_PROMPT,
        )
        if self.model.startswith(_LANGUAGES_MODELS):
            kw["extra_body"] = {"languages": ["ko"], "keywords": STT_KEYWORDS}
        else:  # 예전 모델 (whisper-1, gpt-4o-transcribe 등)
            kw["language"] = "ko"
        res = self.client.audio.transcriptions.create(**kw)
        text = (getattr(res, "text", None) or "").strip()
        return "" if is_hallucination(text) else text

    def recognize(self, audio, expect="command"):
        from stt import _result

        t0 = time.time()
        out = _result(audio, self.engine)
        out["cloud_text"] = ""
        out["cloud_error"] = ""
        if expect == "confirm" and self.fallback is not None:
            ct = _local_confirm(self.fallback, audio)
            if ct:
                out.update(text=ct, mode="vosk-confirm", vosk_text=ct)
                out["seconds"] = time.time() - t0
                return out
        if self.client is not None:
            try:
                text = self.transcribe(audio)
                out.update(text=text, mode="cloud" if text else "", cloud_text=text)
                out["seconds"] = time.time() - t0
                return out
            except Exception as e:  # 인터넷 끊김, 키 오류, 시간 초과 ...
                out["cloud_error"] = f"{type(e).__name__}: {e}"[:200]
        if self.fallback is not None:
            r = self.fallback.recognize(audio, expect=expect)
            out.update(
                text=r.get("text", ""),
                mode="fallback-" + (r.get("mode") or "none"),
                vosk_text=r.get("vosk_text", ""),
                whisper_text=r.get("whisper_text", ""),
            )
        out["seconds"] = time.time() - t0
        return out


# ============================================================
# LLM 명령 해석
# ============================================================
ACTIONS = ["PICK", "SORT", "HOME", "CONFIRM", "CANCEL", "UNKNOWN"]
INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ACTIONS},
        "target_kind": {"type": "string", "enum": ["position", "length", "index", "only", "none"]},
        "target_value": {
            "type": "string",
            "enum": ["left", "center", "right", "longest", "shortest", "1", "2", "3", "4", "none"],
        },
        "dest_slot": {"type": "integer", "enum": [0, 1, 2, 3]},
        "dest_side": {"type": "string", "enum": ["left", "center", "right", "none"]},
        "order": {"type": "string", "enum": ["asc", "desc"]},
        "reason": {"type": "string"},
    },
    "required": [
        "action",
        "target_kind",
        "target_value",
        "dest_slot",
        "dest_side",
        "order",
        "reason",
    ],
    "additionalProperties": False,
}
# 프롬프트는 파일로 따로 둔다 (34문장 테스트로 다듬은 그대로. 고칠 때는 새 버전 파일을 만들고
# config.OPENAI_INTENT_PROMPT를 바꾼 뒤 python cloud.py --test 2 로 회귀 테스트)
INSTRUCTIONS = (
    (config.BASE_DIR / "prompts" / config.OPENAI_INTENT_PROMPT).read_text(encoding="utf-8").strip()
)


VALID_VALUES = {
    "position": {"left", "center", "right"},
    "length": {"longest", "shortest"},
    "index": {"1", "2", "3", "4"},
    "only": {"none"},
}


def validate(data):
    """스키마로는 못 막는 필드 간 규칙 (프롬프트 규칙 4~6, kind-value 짝). → 오류 목록."""
    errs = []
    action = data.get("action")
    if action == "PICK":
        kind, val = data.get("target_kind"), data.get("target_value")
        if kind not in VALID_VALUES:
            errs.append(f"PICK인데 target_kind={kind}")
        elif val not in VALID_VALUES[kind]:
            errs.append(f"target_kind={kind}와 target_value={val} 짝이 맞지 않음")
        if data.get("dest_slot") not in (0, 1, 2, 3):
            errs.append(f"dest_slot 범위 밖: {data.get('dest_slot')}")
        if data.get("dest_slot") != 0 and data.get("dest_side") != "none":
            errs.append("규칙6 위반: dest_slot과 dest_side가 둘 다 지정됨")
    else:
        filled = (
            data.get("target_kind"),
            data.get("target_value"),
            data.get("dest_slot"),
            data.get("dest_side"),
        )
        if filled != ("none", "none", 0, "none"):
            errs.append("규칙4 위반: PICK이 아닌데 대상/칸 필드가 채워짐")
    if action != "SORT" and data.get("order") != "asc":
        errs.append("규칙5 위반: SORT가 아닌데 order != asc")
    return errs


def to_intent(data, text=""):
    """LLM JSON → (Intent 또는 None, action, 오류). 스키마를 믿지 않고 다시 검사한다.
    규칙 위반(validate)이면 UNKNOWN → 실행하지 않는다."""
    from intent import Intent

    action = data.get("action")
    if action not in ACTIONS:
        return None, "UNKNOWN", f"알 수 없는 action: {action}"
    errs = validate(data) if action != "UNKNOWN" else []
    if errs:
        return None, "UNKNOWN", "LLM 결과 규칙 위반: " + "; ".join(errs)
    if action in ("CONFIRM", "CANCEL", "UNKNOWN"):
        return None, action, "" if action != "UNKNOWN" else (data.get("reason") or "해석 불가")
    if action == "HOME":
        return Intent("HOME", text=text), action, ""
    if action == "SORT":
        order = "desc" if data.get("order") == "desc" else "asc"
        return Intent("SORT", order=order, text=text), action, ""

    kind, val = data.get("target_kind"), data.get("target_value")
    if kind == "position" and val in ("left", "center", "right"):
        target = ("position", val)
    elif kind == "length" and val in ("longest", "shortest"):
        target = ("length", val)
    elif kind == "index" and val in ("1", "2", "3", "4"):
        target = ("index", int(val))
    elif kind == "only":
        target = ("only", None)
    else:
        return None, "UNKNOWN", f"대상이 올바르지 않음: {kind}/{val}"
    slot = data.get("dest_slot")
    dest_slot = slot if slot in (1, 2, 3) else None
    side = data.get("dest_side")
    dest_side = side if (dest_slot is None and side in ("left", "center", "right")) else None
    intent = Intent("PICK", target=target, dest_slot=dest_slot, dest_side=dest_side, text=text)
    return intent, action, ""


class LlmIntentParser:
    def __init__(self, client=None, model=None):
        self.model = model or config.OPENAI_INTENT_MODEL
        self.client = client or make_client()

    def parse(self, text):
        """→ {"intent", "action", "error", "reason", "seconds"}. 네트워크 오류는 error에."""
        t0 = time.time()
        out = {
            "intent": None,
            "action": "UNKNOWN",
            "error": "",
            "reason": "",
            "seconds": 0.0,
            "failed": False,  # True = 호출 자체가 실패 (인터넷·키 문제) → 규칙 파서로 대신
            "raw": None,
        }
        try:
            res = self.client.responses.create(
                model=self.model,
                instructions=INSTRUCTIONS,
                input=text,
                reasoning={"effort": config.OPENAI_INTENT_EFFORT},
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "robot_command",
                        "schema": INTENT_SCHEMA,
                        "strict": True,
                    }
                },
                store=False,  # 명령 문장을 OpenAI 쪽에 저장하지 않음
            )
            data = json.loads(res.output_text)
        except Exception as e:
            out["error"] = f"LLM 호출 실패: {type(e).__name__}: {e}"[:200]
            out["failed"] = True
            out["seconds"] = time.time() - t0
            return out
        out["raw"] = data
        intent, action, err = to_intent(data, text)
        out.update(intent=intent, action=action, error=err, reason=data.get("reason", ""))
        out["seconds"] = time.time() - t0
        return out


FIELDS = ["action", "target_kind", "target_value", "dest_slot", "dest_side", "order"]


def run_eval(parser, repeat=1):
    """llm_cases.CASES 회귀 테스트. 프롬프트·모델을 바꿀 때마다 2회 이상 돌릴 것."""
    import csv

    from llm_cases import CASES

    rows, scores = [], []
    t0 = time.time()
    for k in range(1, repeat + 1):
        ok = 0
        print(f"\n===== {k}회차 =====")
        for text, exp in CASES:
            r = parser.parse(text)
            got = r["raw"] or {}
            diff = {f: (got.get(f), v) for f, v in exp.items() if got.get(f) != v}
            passed = (
                not diff and not r["error"].startswith("LLM 결과 규칙 위반") and not r["failed"]
            )
            ok += passed
            print(f"[{'PASS' if passed else 'FAIL'}] {text}")
            if not passed:
                print(f"       { ({f: got.get(f) for f in FIELDS}) }  {r['error']}")
                if diff:
                    print(f"       기대와 다름(실제, 기대): {diff}")
            rows.append([k, text, int(passed), json.dumps(got, ensure_ascii=False), r["error"]])
        scores.append(ok)
        print(f"{k}회차 정답 {ok}/{len(CASES)}")
    print(
        f"\n결과 {' / '.join(f'{s}/{len(CASES)}' for s in scores)}  |  "
        f"model={parser.model} effort={config.OPENAI_INTENT_EFFORT}  |  {time.time() - t0:.1f}s"
    )
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.LOG_DIR / time.strftime("llm_eval_%Y%m%d_%H%M%S.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["run", "text", "passed", "llm_json", "error"])
        w.writerows(rows)
    print("저장:", path)


if __name__ == "__main__":
    import sys

    ok, msg = api_ready()
    if not ok:
        raise SystemExit(msg)
    p = LlmIntentParser()
    args = sys.argv[1:]
    if args and args[0] == "--test":
        run_eval(p, int(args[1]) if len(args) > 1 else 1)
        raise SystemExit
    for s in args or ["오른쪽에 있는 길쭉한 거 두 번째 칸에 좀 놔 줘"]:
        r = p.parse(s)
        desc = r["intent"].describe() if r["intent"] else r["action"]
        print(f"'{s}' → {desc}  ({r['seconds']:.2f}s) {r['reason']} {r['error']}")
