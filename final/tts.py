"""
음성 응답 (TTS): 윈도우 기본 음성 엔진으로 로봇이 말로 되묻고 결과를 알려준다.

백엔드 (위에서부터 쓸 수 있는 것을 자동 선택, 모두 오프라인)
  1. sapi        pywin32로 윈도우 SAPI 직접 호출. 비동기라 GUI가 멈추지 않고 바로 끊을 수 있다.
                 설치: pip install pywin32
  2. powershell  추가 설치 없이 PowerShell(System.Speech)로 말한다.
                 말할 때마다 프로세스를 띄워서 시작이 0.5~1초 늦다.
  3. none        말하지 않고 콘솔에만 출력 (윈도우가 아니거나 둘 다 실패)

한국어 음성이 없으면 영어 음성으로 한국어를 읽어서 알아듣기 어렵다.
  → 윈도우 설정 > 시간 및 언어 > 음성 > 음성 추가 > 한국어

단독 실행 (kw2026 activate 후)
  python tts.py                 # 백엔드·음성 목록 출력 후 시험 문장 읽기
  python tts.py "읽을 문장"
"""

import re
import subprocess
import sys

import config

try:
    import win32com.client  # pywin32
except ImportError:
    win32com = None

SVSF_ASYNC = 1  # SAPI: 비동기로 말하기
SVSF_PURGE = 2  # SAPI: 말하던 것을 끊고 새로 말하기
KOREAN_HINTS = ("korean", "한국어", "heami", "ko-kr")


def clean_for_speech(text):
    """화면용 문구를 읽기 좋게 다듬는다: 괄호 설명 제거, 기호를 말로."""
    t = re.sub(r"\s*\([^)]*\)", "", text or "")
    t = t.replace("→", ", ").replace("->", ", ").replace("mm", " 밀리미터")
    t = re.sub(r"P([1-9])", r"\1번 칸", t)
    t = re.sub(r"#(\d+)", r"\1번", t)
    t = re.sub(r"\s+", " ", t)
    return re.sub(r"\s+,", ",", t).strip(" ,")


class Speaker:
    def __init__(self, enabled=None, rate=None, volume=None):
        self.enabled = config.TTS_ENABLED if enabled is None else enabled
        self.rate = config.TTS_RATE if rate is None else rate
        self.volume = config.TTS_VOLUME if volume is None else volume
        self.backend = "none"
        self.voice_name = "-"
        self.message = ""
        self._sapi = None
        self._proc = None
        self._init_backend()

    @property
    def available(self):
        return self.backend != "none"

    # ---------------- 초기화 ----------------
    def _init_backend(self):
        if not sys.platform.startswith("win"):
            self.message = "윈도우가 아니라 음성 응답 없음 (콘솔 출력만)"
            return
        if win32com is not None:
            try:
                sp = win32com.client.Dispatch("SAPI.SpVoice")
                voices = sp.GetVoices()
                names = [voices.Item(i).GetDescription() for i in range(voices.Count)]
                for i, name in enumerate(names):
                    if any(h in name.lower() for h in KOREAN_HINTS):
                        sp.Voice = voices.Item(i)
                        break
                sp.Rate = int(self.rate)
                sp.Volume = int(self.volume)
                self._sapi = sp
                self.backend = "sapi"
                self.voice_name = sp.Voice.GetDescription()
                self.message = f"SAPI, 음성: {self.voice_name}"
                if not any(h in self.voice_name.lower() for h in KOREAN_HINTS):
                    self.message += " (한국어 음성 없음 → 윈도우 설정에서 추가)"
                return
            except Exception as e:  # COM 오류 등 → PowerShell로 대체
                self.message = f"SAPI 초기화 실패({e}) → PowerShell 사용"
        self.backend = "powershell"
        self.voice_name = "System.Speech (ko-KR 우선)"
        if not self.message:
            self.message = "PowerShell 사용 (pip install pywin32 하면 더 빠름)"

    # ---------------- 말하기 ----------------
    def say(self, text, interrupt=True):
        """비동기로 말한다. interrupt=True면 말하던 것을 끊고 새로 말한다."""
        text = clean_for_speech(text)
        if not text:
            return
        print(f"[TTS] {text}")
        if not self.enabled or not self.available:
            return
        try:
            if self.backend == "sapi":
                flags = SVSF_ASYNC | (SVSF_PURGE if interrupt else 0)
                self._sapi.Speak(text, flags)
            elif self.backend == "powershell":
                if interrupt:
                    self.stop()
                cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
                self._proc = subprocess.Popen(
                    cmd + [self._ps_script(text)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except Exception as e:
            print(f"[TTS] 말하기 실패: {e}")

    def _ps_script(self, text):
        safe = text.replace("'", "''")
        rate = max(-10, min(10, int(self.rate)))
        vol = max(0, min(100, int(self.volume)))
        return (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "try { $s.SelectVoiceByHints('NotSet', 'NotSet', 0, "
            "[System.Globalization.CultureInfo]'ko-KR') } catch {}; "
            f"$s.Rate = {rate}; $s.Volume = {vol}; $s.Speak('{safe}')"
        )

    def stop(self):
        """말하던 것을 즉시 끊는다 (녹음 시작 전에 호출: 스피커 소리가 마이크에 들어가지 않게)."""
        try:
            if self.backend == "sapi" and self._sapi is not None:
                self._sapi.Speak("", SVSF_ASYNC | SVSF_PURGE)
            elif self._proc is not None and self._proc.poll() is None:
                self._proc.kill()
        except Exception as e:
            print(f"[TTS] 정지 실패: {e}")
        finally:
            self._proc = None

    def set_enabled(self, on):
        self.enabled = bool(on)
        if not self.enabled:
            self.stop()


def list_voices():
    if win32com is None:
        return []
    try:
        voices = win32com.client.Dispatch("SAPI.SpVoice").GetVoices()
        return [voices.Item(i).GetDescription() for i in range(voices.Count)]
    except Exception:
        return []


if __name__ == "__main__":
    import time

    sp = Speaker(enabled=True)
    print("백엔드:", sp.backend, "|", sp.message)
    for v in list_voices():
        print("  음성:", v)
    default = "왼쪽 막대를 3번 칸에 놓을까요? 실행이라고 말하면 시작합니다."
    msg = sys.argv[1] if len(sys.argv) > 1 else default
    sp.say(msg)
    time.sleep(6)  # 비동기라 바로 끝나지 않게 잠시 기다림
