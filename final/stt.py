"""
음성 인식 (6단계): 누르고 말하기 + 인식 엔진 (config.STT_ENGINE)

엔진
  "cloud"  (기본) OpenAI 음성 인식 (cloud.py). 인터넷·API 키 필요.
           승인 대기 중의 짧은 대답(네/실행/취소)은 먼저 로컬 Vosk 문법으로 확인하고,
           인터넷·키·API 오류가 나면 로컬 Vosk(config.CLOUD_FALLBACK_ENGINE)로 대신 인식
  "vosk"   Vosk 한국어 소형 모델. 빠르고 오프라인. 명령 문장 목록(문법)으로 제한해서 인식

설치 (kw2026 activate 후)
  pip install -r requirements.txt        (vosk, sounddevice, openai)
  Vosk 모델: https://alphacephei.com/vosk/models → vosk-model-small-ko-0.22.zip
             → final/models 폴더에 압축 해제 (config.VOSK_MODEL_DIR)

Vosk 문법 제한
  - 목록(intent.grammar_phrases)에 "[unk]"를 넣어서, 목록에 없는 말은 억지로 끼워 맞추지 않고
    "모름"으로 처리한 뒤 제한 없는 인식으로 넘어간다
  - 모델 사전에 없는 단어가 들어간 문장은 목록에서 뺀다 (Vosk는 그 단어를 조용히 무시하기 때문).
    빠진 단어는 GUI 작업 로그 / 단독 실행 화면에 출력

단독 실행
  python stt.py --devices               # 마이크 목록
  python stt.py                         # Enter로 녹음 시작/끝 → 인식 결과·해석·시간 (q = 종료)
  python stt.py --engine vosk           # 엔진 골라서
  python stt.py --test 3                # 인식률 테스트 (현재 엔진) → logs/stt_test_*.csv
  python stt.py --compare 3             # 같은 녹음으로 vosk / cloud 비교
                                        #   → logs/stt_compare_*/ (wav + manifest + 결과 csv)
  python stt.py --eval logs/stt_compare_20261205_150000   # 저장된 녹음으로 다시 비교
  python stt.py --wav a.wav             # 녹음 파일(16kHz 모노 권장)로 인식
"""

import argparse
import csv
import json
import time
import wave
from pathlib import Path

import config
import numpy as np

try:
    import vosk

    vosk.SetLogLevel(-1)
except ImportError:
    vosk = None

try:
    import sounddevice as sd
except (ImportError, OSError):  # PortAudio가 없으면 OSError
    sd = None

SAMPLE_RATE = 16000

# 음성 인식 모델이 조용할 때 지어내는 것으로 알려진 문장 조각 (공백·문장부호 지운 뒤 비교)
HALLUCINATION_PARTS = [
    "시청해주셔서",
    "시청해주세요",
    "끝까지시청",
    "구독",
    "좋아요와",
    "알림설정",
    "다음영상",
    "자막",
    "mbc",
    "kbs",
    "sbs",
    "♪",
]
HALLUCINATION_EXACT = {"감사합니다", "고맙습니다", "네감사합니다", "감사합니다감사합니다"}


def _norm(text):
    from intent import normalize

    return normalize(text)


def is_hallucination(text):
    t = _norm(text)
    if not t:
        return False
    return t in HALLUCINATION_EXACT or any(p in t for p in HALLUCINATION_PARTS)


def check_available(engine=None):
    """(사용 가능 여부, 안내 문구). cloud는 키가 없어도 Vosk가 있으면 사용 가능."""
    engine = engine or config.STT_ENGINE
    if sd is None:
        return False, "sounddevice 사용 불가 → pip install sounddevice (마이크 라이브러리)"
    if engine == "cloud":
        import cloud

        ok, msg = cloud.api_ready()
        lok, lmsg = check_available(config.CLOUD_FALLBACK_ENGINE)
        if ok:
            return True, "사용 가능" if lok else f"사용 가능 (로컬 대체 없음: {lmsg})"
        if lok:
            return True, f"클라우드 못 씀 → 로컬만 ({msg})"
        return False, f"{msg} / {lmsg}"
    if vosk is None:
        return False, "vosk 미설치 → pip install vosk"
    if not config.VOSK_MODEL_DIR.exists():
        return False, f"Vosk 모델 폴더 없음: {config.VOSK_MODEL_DIR}"
    return True, "사용 가능"


def ufo_inputs():
    """허용되는 UFO 입력 장치 번호와 표시 이름을 우선순위대로 반환한다."""
    if sd is None:
        return []
    hostapis = sd.query_hostapis()
    priority = {"Windows WASAPI": 0, "MME": 1, "Windows DirectSound": 2, "Windows WDM-KS": 3}
    allowed = config.STT_DEVICE_NAME.casefold()
    inputs = []
    for index, dev in enumerate(sd.query_devices()):
        name = dev["name"]
        lower = name.casefold()
        is_mix = any(term in lower for term in ("stereo mix", "스테레오 믹스", "loopback"))
        if dev["max_input_channels"] > 0 and allowed and allowed in lower and not is_mix:
            api = hostapis[dev["hostapi"]]["name"]
            inputs.append((priority.get(api, len(priority)), index, f"{name} [{api}]"))
    return [(index, label) for _, index, label in sorted(inputs)]


def resolve_input(device=None):
    inputs = ufo_inputs()
    if not inputs:
        raise RuntimeError(f"{config.STT_DEVICE_NAME} 마이크를 찾을 수 없습니다.")
    requested = config.STT_DEVICE if device is None else device
    if requested is None:
        return inputs[0][0]
    if any(index == requested for index, _ in inputs):
        return requested
    raise RuntimeError(f"선택한 입력 {requested}번은 사용할 수 있는 UFO 마이크가 아닙니다.")


def resample(audio, src_rate, dst_rate=SAMPLE_RATE):
    """int16 모노 → dst_rate (선형 보간). 마이크가 16kHz를 지원하지 않을 때만 쓴다."""
    if src_rate == dst_rate or len(audio) == 0:
        return audio
    n_out = int(round(len(audio) * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio.astype(np.float32)).astype(np.int16)


# ============================================================
# 녹음 (누르고 말하기)
# ============================================================
class Recorder:
    def __init__(self, device=None, max_seconds=config.STT_MAX_SECONDS):
        self.device = device
        self.max_seconds = max_seconds
        self.stream = None
        self.chunks = []
        self.rate = SAMPLE_RATE
        self.t0 = 0.0

    @property
    def recording(self):
        return self.stream is not None

    def _callback(self, indata, _frames, _time_info, _status):
        if time.time() - self.t0 <= self.max_seconds:
            self.chunks.append(indata[:, 0].copy())

    def start(self):
        if sd is None:
            raise RuntimeError("sounddevice 미설치")
        device = resolve_input(self.device)
        self.chunks = []
        self.t0 = time.time()
        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                device=device,
                callback=self._callback,
            )
            self.rate = SAMPLE_RATE
        except Exception:
            # 16kHz를 못 받는 장치 → 장치 기본 샘플레이트로 녹음 후 변환
            info = sd.query_devices(device, "input")
            self.rate = int(info["default_samplerate"])
            stream = sd.InputStream(
                samplerate=self.rate,
                channels=1,
                dtype="int16",
                device=device,
                callback=self._callback,
            )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self.stream = stream

    def stop(self):
        """녹음을 멈추고 16kHz int16 배열을 돌려준다."""
        if self.stream is None:
            return np.zeros(0, np.int16)
        try:
            self.stream.stop()
            self.stream.close()
        finally:
            self.stream = None
        audio = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.int16)
        return resample(audio, self.rate)

    def elapsed(self):
        return time.time() - self.t0 if self.recording else 0.0


# ============================================================
# 인식기 (세 엔진 모두 recognize(audio, expect) → dict)
#   expect: "command" = 명령 문장을 기대 / "confirm" = 승인 대기 중 (네/실행/취소)
#   dict: text, mode(실제로 결과를 낸 방식), engine, seconds, audio_seconds,
#         vosk_text (로그·비교용). cloud는 cloud_text, cloud_error도 넣는다
# ============================================================
def _result(audio, engine):
    return {
        "text": "",
        "mode": "",
        "engine": engine,
        "grammar_text": "",
        "free_text": "",
        "vosk_text": "",
        "audio_seconds": len(audio) / SAMPLE_RATE,
        "seconds": 0.0,
    }


class SpeechRecognizer:
    """Vosk. phrases = 명령 문법, confirm = 승인 대기용 짧은 대답 문법."""

    engine = "vosk"

    def __init__(
        self, model_dir=config.VOSK_MODEL_DIR, phrases=None, mode=config.STT_MODE, confirm=None
    ):
        if vosk is None:
            raise RuntimeError("vosk 미설치")
        t0 = time.time()
        self.model = vosk.Model(str(model_dir))
        self.load_seconds = time.time() - t0
        self.mode = mode
        self.missing_words = []
        self.grammar = self._grammar(phrases)
        self.confirm_grammar = self._grammar(confirm)
        self.grammar_error = None
        self.note = (
            "Vosk 사전에 없는 단어(문법에서 뺌): " + ", ".join(self.missing_words)
            if self.missing_words
            else ""
        )

    def _known(self, word):
        find = getattr(self.model, "find_word", None)
        if find is None:  # 오래된 vosk: 확인 불가 → 있다고 본다
            return True
        try:
            return find(word) != -1
        except Exception:
            return True

    def _grammar(self, phrases):
        """사전에 없는 단어가 든 문장은 빼고, "[unk]"를 붙인 JSON 문법."""
        if not phrases:
            return None
        kept = []
        for ph in phrases:
            missing = [w for w in ph.split() if not self._known(w)]
            if missing:
                self.missing_words += [w for w in missing if w not in self.missing_words]
            else:
                kept.append(ph)
        return json.dumps(kept + ["[unk]"], ensure_ascii=False) if kept else None

    def _run(self, audio, grammar):
        if grammar:
            rec = vosk.KaldiRecognizer(self.model, SAMPLE_RATE, grammar)
        else:
            rec = vosk.KaldiRecognizer(self.model, SAMPLE_RATE)
        rec.AcceptWaveform(audio.astype(np.int16).tobytes())
        text = json.loads(rec.FinalResult()).get("text", "")
        return text.replace("[unk]", "").strip()

    def confirm_text(self, audio):
        """승인 대기용: 짧은 대답 문법으로만 인식. 목록에 없는 말이면 빈 문자열."""
        if not self.confirm_grammar or self.grammar_error:
            return ""
        try:
            return self._run(audio, self.confirm_grammar)
        except Exception as e:
            self.grammar_error = str(e)
            return ""

    def recognize(self, audio, expect="command"):
        t0 = time.time()
        out = _result(audio, self.engine)
        if expect == "confirm":
            ct = self.confirm_text(audio)
            if ct:
                out.update(text=ct, mode="vosk-confirm", vosk_text=ct)
                out["seconds"] = time.time() - t0
                return out
        use_grammar = (
            self.mode in ("grammar", "grammar_then_free")
            and self.grammar
            and not self.grammar_error
        )
        if use_grammar:
            try:
                out["grammar_text"] = self._run(audio, self.grammar)
            except Exception as e:  # 모델이 문법 제한을 지원하지 않는 경우 → 이후 자유 인식만
                self.grammar_error = str(e)
        if out["grammar_text"]:
            out["text"], out["mode"] = out["grammar_text"], "vosk-grammar"
        elif self.mode != "grammar":
            out["free_text"] = self._run(audio, None)
            out["text"], out["mode"] = out["free_text"], "vosk-free"
        out["vosk_text"] = out["text"]
        out["seconds"] = time.time() - t0
        return out


def load_recognizer(engine=None):
    """GUI·단독 실행 공용. cloud는 로컬 Vosk를 대체 인식기로 함께 만든다."""
    from intent import confirm_phrases, grammar_phrases

    engine = engine or config.STT_ENGINE
    if engine == "cloud":
        import cloud

        try:
            local = load_recognizer(config.CLOUD_FALLBACK_ENGINE)
        except Exception as e:
            local = None
            local_err = f"로컬 대체 인식기 못 씀: {e}"
        else:
            local_err = ""
        r = cloud.CloudRecognizer(fallback=local)
        notes = [n for n in (r.note, getattr(local, "note", ""), local_err) if n]
        r.note = " / ".join(notes)
        if r.client is None and local is None:
            raise RuntimeError(r.note)
        return r
    return SpeechRecognizer(phrases=grammar_phrases(), confirm=confirm_phrases())


# ============================================================
# 단독 실행
# ============================================================
TEST_SENTENCES = [  # 인식률 테스트용. 문법 목록에 없는 표현도 섞어 둠 (vosk / cloud 비교용)
    "왼쪽 막대 집어",
    "오른쪽 막대 집어",
    "가운데 막대 집어",
    "왼쪽 막대 오른쪽에 놔",
    "긴 막대 집어",
    "짧은 막대 왼쪽에 놔",
    "두 번째 막대 집어",
    "길이 순서대로 정렬해",
    "홈으로 가",
    "왼쪽 막대 좀 잡아 줄래",
    "오른쪽에 있는 거 두 번째 칸으로 옮겨 줘",
    "제일 긴 막대를 첫 번째 칸에 올려 줘",
    "실행",
    "네",
    "취소",
]


def _same_intent(a, b):
    if a is None or b is None:
        return False
    return (a.action, a.target, a.dest_slot, a.dest_side, a.order) == (
        b.action,
        b.target,
        b.dest_slot,
        b.dest_side,
        b.order,
    )


def _expect_of(sentence):
    from intent import is_cancel, is_confirm

    return "confirm" if is_confirm(sentence) or is_cancel(sentence) else "command"


def _judge(text, expected):
    """인식 문장이 기대 문장과 '같은 명령'인지 (승인어는 승인어끼리, 취소어는 취소어끼리)."""
    from intent import is_cancel, is_confirm, parse

    if is_confirm(expected):
        return is_confirm(text)
    if is_cancel(expected):
        return is_cancel(text)
    return _same_intent(parse(text).intent, parse(expected).intent)


def _record_console():
    rec = Recorder()
    input("  Enter → 녹음 시작 ")
    rec.start()
    input("  말한 뒤 Enter → 녹음 끝 ")
    return rec.stop()


def _print_loaded(r):
    print(f"로드 완료 ({r.load_seconds:.1f}s), 엔진 = {r.engine} ({r.mode})")
    if getattr(r, "note", ""):
        print("  참고:", r.note)


def run_interactive(r):
    from intent import is_cancel, is_confirm, parse

    print("말하고 싶은 명령을 녹음하세요. 승인어를 시험하려면 'c' 입력 후 녹음 (q = 종료)")
    while True:
        cmd = input("\nEnter = 명령 녹음 / c = 승인어 녹음 / q = 종료: ").strip().lower()
        if cmd == "q":
            break
        expect = "confirm" if cmd == "c" else "command"
        audio = _record_console()
        if len(audio) < config.STT_MIN_SECONDS * SAMPLE_RATE:
            print("  너무 짧음")
            continue
        res = r.recognize(audio, expect=expect)
        print(
            f"  인식({res['mode'] or '-'}): '{res['text']}'   "
            f"[vosk '{res['vosk_text']}' / cloud '{res.get('cloud_text', '')}']"
        )
        print(f"  녹음 {res['audio_seconds']:.1f}s, 인식 {res['seconds']:.2f}s")
        p = parse(res["text"])
        print(
            "  해석:",
            p.intent.describe() if p.intent else p.error,
            "| 승인어" if is_confirm(res["text"]) else "",
            "| 취소어" if is_cancel(res["text"]) else "",
        )


def _summary(rows, engines):
    """rows: [expected, trial, wav, engine, text, mode, seconds, correct]"""
    print("\n===== 결과 =====")
    head = f"  {'문장':<24}" + "".join(f"{e:>10}" for e in engines)
    print(head)
    for sent in dict.fromkeys(r[0] for r in rows):
        cells = []
        for e in engines:
            rs = [x for x in rows if x[0] == sent and x[3] == e]
            cells.append(f"{sum(x[7] for x in rs)}/{len(rs)}")
        print(f"  {sent[:24]:<24}" + "".join(f"{c:>10}" for c in cells))
    print("  " + "-" * (24 + 10 * len(engines)))
    for e in engines:
        rs = [x for x in rows if x[3] == e]
        ok = sum(x[7] for x in rs)
        avg_t = np.mean([float(x[6]) for x in rs]) if rs else 0.0
        print(
            f"  {e:<8} 정답 {ok}/{len(rs)} = {100 * ok / max(1, len(rs)):.0f}%,"
            f"  평균 인식 시간 {avg_t:.2f}s"
        )


def _write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            ["expected", "trial", "wav", "engine", "recognized", "mode", "seconds", "correct"]
        )
        w.writerows(rows)
    print("저장:", path)


def run_test(r, repeat):
    rows = []
    print(f"인식률 테스트 ({r.engine}): 문장 {len(TEST_SENTENCES)}개 × {repeat}회.")
    for sent in TEST_SENTENCES:
        for k in range(1, repeat + 1):
            print(f"\n[{sent}]  ({k}/{repeat})")
            audio = _record_console()
            res = r.recognize(audio, expect=_expect_of(sent))
            ok = int(_judge(res["text"], sent))
            print(
                f"  → '{res['text']}' ({res['mode']}, {res['seconds']:.2f}s)  "
                f"{'정답' if ok else '오답'}"
            )
            rows.append([sent, k, "", r.engine, res["text"], res["mode"], res["seconds"], ok])
    _summary(rows, [r.engine])
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    _write_rows(config.LOG_DIR / time.strftime("stt_test_%Y%m%d_%H%M%S.csv"), rows)


def _compare_engines():
    """비교할 수 있는 엔진을 모두 (vosk, cloud 중 준비된 것)."""
    from intent import confirm_phrases, grammar_phrases

    engines = {}
    try:
        engines["vosk"] = SpeechRecognizer(phrases=grammar_phrases(), confirm=confirm_phrases())
    except Exception as e:
        print("  vosk 빠짐:", e)
    try:
        import cloud

        c = cloud.CloudRecognizer(fallback=None)
        if c.client is not None:
            engines["cloud"] = c
        else:
            print("  cloud 빠짐:", c.note)
    except Exception as e:
        print("  cloud 빠짐:", e)
    for r in engines.values():
        _print_loaded(r)
    if not engines:
        raise SystemExit("비교할 엔진이 없음")
    return engines


def _evaluate(engines, items):
    """items: [(expected, trial, wav경로)] → rows"""
    rows = []
    for sent, k, wav_path in items:
        audio = read_wav(str(wav_path))
        line = f"[{sent}] {k}:"
        for name, r in engines.items():
            res = r.recognize(audio, expect=_expect_of(sent))
            ok = int(_judge(res["text"], sent))
            rows.append(
                [sent, k, Path(wav_path).name, name, res["text"], res["mode"], res["seconds"], ok]
            )
            line += f"  {name}='{res['text']}'{'O' if ok else 'X'}"
        print(line)
    return rows


def run_compare(repeat):
    engines = _compare_engines()
    out_dir = config.LOG_DIR / time.strftime("stt_compare_%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    print(f"\n엔진 비교: 문장 {len(TEST_SENTENCES)}개 × {repeat}회. 화면의 문장을 그대로 말하세요.")
    for i, sent in enumerate(TEST_SENTENCES):
        for k in range(1, repeat + 1):
            print(f"\n[{sent}]  ({k}/{repeat})")
            audio = _record_console()
            wav_path = out_dir / f"s{i:02d}_t{k}.wav"
            write_wav(str(wav_path), audio)
            items.append((sent, k, wav_path))
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["expected", "trial", "wav"])
        w.writerows([(s, k, p.name) for s, k, p in items])
    print("\n인식 중...")
    rows = _evaluate(engines, items)
    _summary(rows, list(engines))
    _write_rows(out_dir / "results.csv", rows)


def run_eval(folder):
    folder = Path(folder)
    with open(folder / "manifest.csv", encoding="utf-8-sig") as f:
        items = [(r["expected"], int(r["trial"]), folder / r["wav"]) for r in csv.DictReader(f)]
    engines = _compare_engines()
    rows = _evaluate(engines, items)
    _summary(rows, list(engines))
    _write_rows(folder / time.strftime("results_%Y%m%d_%H%M%S.csv"), rows)


def read_wav(path):
    with wave.open(path, "rb") as wf:
        if wf.getsampwidth() != 2:
            raise SystemExit("16비트 PCM wav만 지원")
        data = np.frombuffer(wf.readframes(wf.getnframes()), np.int16)
        if wf.getnchannels() > 1:
            data = data.reshape(-1, wf.getnchannels())[:, 0]
        return resample(data, wf.getframerate())


def write_wav(path, audio):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.astype(np.int16).tobytes())


def main(argv=None):
    ap = argparse.ArgumentParser(description="음성 인식 테스트 (cloud / Vosk)")
    ap.add_argument("--devices", action="store_true", help="마이크 목록 출력")
    ap.add_argument("--engine", default=config.STT_ENGINE, choices=["cloud", "vosk"])
    ap.add_argument("--test", type=int, default=0, help="인식률 테스트 반복 횟수 (현재 엔진)")
    ap.add_argument("--compare", type=int, default=0, help="준비된 엔진 모두 비교 (반복 횟수)")
    ap.add_argument("--eval", default=None, help="저장된 비교 폴더로 다시 비교")
    ap.add_argument("--wav", default=None)
    ap.add_argument(
        "--mode", default=config.STT_MODE, choices=["grammar_then_free", "free", "grammar"]
    )
    a = ap.parse_args(argv)

    if a.devices:
        if sd is None:
            raise SystemExit("sounddevice 미설치")
        print(sd.query_devices())
        return
    if a.eval:
        run_eval(a.eval)
        return

    if not a.wav:
        ok, msg = (sd is not None, "sounddevice 미설치") if a.compare else check_available(a.engine)
        if not ok:
            raise SystemExit(f"STT 사용 불가: {msg}")
        try:
            resolve_input()
        except (RuntimeError, sd.PortAudioError) as exc:
            raise SystemExit(f"STT 사용 불가: {exc}") from exc
    if a.compare:
        run_compare(a.compare)
        return

    print("모델 로드 중...")
    recognizer = load_recognizer(a.engine)
    if isinstance(recognizer, SpeechRecognizer):
        recognizer.mode = a.mode
    _print_loaded(recognizer)

    if a.wav:
        res = recognizer.recognize(read_wav(a.wav))
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif a.test:
        run_test(recognizer, a.test)
    else:
        run_interactive(recognizer)


if __name__ == "__main__":
    main()
