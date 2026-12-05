"""LLM 명령 해석 회귀 테스트 문장 (프롬프트 v3를 다듬을 때 쓴 34문장).

(입력, 기대값) - 기대값에는 비교할 필드만 적는다.
실행: python cloud.py --test 2   (실제 OpenAI 호출, 키 필요, 비용 발생)
프롬프트·모델을 바꿀 때마다 2회 이상 돌릴 것 (같은 입력도 실행마다 결과가 달라질 수 있음).
"""

CASES = [
    # 프롬프트 예시
    (
        "왼쪽 막대 집어",
        dict(
            action="PICK",
            target_kind="position",
            target_value="left",
            dest_slot=0,
            dest_side="none",
        ),
    ),
    (
        "제일 긴 거 두 번째 칸에 놔 줘",
        dict(
            action="PICK",
            target_kind="length",
            target_value="longest",
            dest_slot=2,
            dest_side="none",
        ),
    ),
    (
        "왼쪽 거 말고 오른쪽 거 가운데에 둬",
        dict(
            action="PICK",
            target_kind="position",
            target_value="right",
            dest_slot=0,
            dest_side="center",
        ),
    ),
    (
        "세 번째 막대 피원에",
        dict(action="PICK", target_kind="index", target_value="3", dest_slot=1),
    ),
    ("짧은 것부터 줄 세워", dict(action="SORT", order="asc")),
    ("긴 순서대로 정렬해 줘", dict(action="SORT", order="desc")),
    ("처음 자리로 돌아가", dict(action="HOME")),
    ("응 그렇게 해", dict(action="CONFIRM")),
    ("아니 하지 마", dict(action="CANCEL")),
    ("빨간 막대 집어", dict(action="UNKNOWN")),
    ("오늘 날씨 어때", dict(action="UNKNOWN")),
    # 음성 인식 오류 / 띄어쓰기
    (
        "왼쪽꺼 집어줘",
        dict(action="PICK", target_kind="position", target_value="left", dest_slot=0),
    ),
    (
        "제일짧은거 삼번자리에 놔",
        dict(action="PICK", target_kind="length", target_value="shortest", dest_slot=3),
    ),
    (
        "두번째 막대 피투에 놔줘",
        dict(action="PICK", target_kind="index", target_value="2", dest_slot=2),
    ),
    (
        "가운데놈 오른편에 놔",
        dict(action="PICK", target_kind="position", target_value="center", dest_side="right"),
    ),
    ("원위치", dict(action="HOME")),
    # 같은 위치 단어 두 번 (규칙 3)
    (
        "오른쪽 거 오른쪽에 놔",
        dict(
            action="PICK",
            target_kind="position",
            target_value="right",
            dest_slot=0,
            dest_side="right",
        ),
    ),
    (
        "가운데 거 왼쪽으로 옮겨",
        dict(action="PICK", target_kind="position", target_value="center", dest_side="left"),
    ),
    # 부정 (규칙 2)
    ("긴 거 빼고 짧은 거 집어", dict(action="PICK", target_kind="length", target_value="shortest")),
    (
        "첫 번째 대신 네 번째 막대 1번 칸에",
        dict(action="PICK", target_kind="index", target_value="4", dest_slot=1),
    ),
    # 대상 미지정
    (
        "막대 집어서 2번 칸에 놔",
        dict(action="PICK", target_kind="only", target_value="none", dest_slot=2),
    ),
    # 확인/취소 경계
    ("좋아 실행해", dict(action="CONFIRM")),
    ("그만 멈춰", dict(action="CANCEL")),
    # 지원하지 않는 것 → UNKNOWN 기대
    ("제일 무거운 거 집어", dict(action="UNKNOWN")),
    ("다섯 번째 막대 집어", dict(action="UNKNOWN")),
    ("왼쪽 거 4번 칸에 놔", dict(action="UNKNOWN")),
    ("오른쪽에서 두 번째 막대 집어", dict(action="UNKNOWN")),
    ("왼쪽 거 1번에 놓고 오른쪽 거 3번에 놔", dict(action="UNKNOWN")),
    ("왼쪽 거 말고", dict(action="UNKNOWN")),
    # v2에서 추가한 확인용
    ("정렬해 줘", dict(action="SORT", order="asc")),
    (
        "가운데에 놔",
        dict(action="PICK", target_kind="only", target_value="none", dest_side="center"),
    ),
    ("오른쪽에서 세 번째 거 피원에", dict(action="UNKNOWN")),
    ("제일 긴 거 육번 칸에", dict(action="UNKNOWN")),
    ("네 그렇게 놔 줘", dict(action="CONFIRM")),
]
