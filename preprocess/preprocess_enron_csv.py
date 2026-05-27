import re
import pandas as pd
from email import message_from_string
from email.policy import default


INPUT_CSV = "/Users/lmj/Documents/GitHub/MLP/preprocess/emails.csv"
OUTPUT_CSV = "enron_preprocessed.csv"


def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text)

    # HTML 태그 제거
    text = re.sub(r"<[^>]+>", " ", text)

    # 이메일 주소 제거
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " ", text)

    # URL 제거
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # 원문 답장/전달 내용 제거
    text = re.sub(r"-----Original Message-----.*", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"On .* wrote:.*", " ", text, flags=re.DOTALL | re.IGNORECASE)

    # 서명 제거
    text = re.sub(r"\n--\s*\n.*", " ", text, flags=re.DOTALL)
    text = re.sub(r"\nRegards,.*", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"\nBest regards,.*", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"\nThanks,.*", " ", text, flags=re.DOTALL | re.IGNORECASE)

    # 특수 공백 정리
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_subject_body(raw_message):
    # 이메일 원본 문자열을 Message 객체로 변환
    msg = message_from_string(str(raw_message), policy=default)
    # 이메일 제목 추출
    subject = msg.get("Subject", "")

    # 본문 초기화
    body = ""
    # 멀티파트 이메일인지 확인
    if msg.is_multipart():
        # 각 파트를 순회하면서 text/plain 타입만 추출
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                try:
                    # 바이너리 데이터를 문자열로 디코딩
                    body += part.get_payload(decode=True).decode(errors="ignore")
                except:
                    # 디코딩 실패 시 원본 payload를 문자열로 저장
                    body += str(part.get_payload())
    else:
        # 일반 텍스트 이메일 처리
        payload = msg.get_payload(decode=True)

        if payload:
            # payload가 존재하면 디코딩
            body = payload.decode(errors="ignore")
        else:
            # payload가 없으면 그대로 문자열 변환
            body = str(msg.get_payload())
    # 제목/본문 텍스트 정리
    subject = clean_text(subject)
    body = clean_text(body)
    # 정리된 제목과 본문 반환
    return subject, body


def create_urgent_label(text):
    # 긴급도를 판단하기 위한 키워드 목록
    urgent_keywords = [
        "urgent",              # 긴급
        "asap",                # 가능한 빨리
        "immediately",         # 즉시
        "right now",           # 지금 당장
        "deadline",            # 마감
        "due today",           # 오늘까지
        "critical",            # 매우 중요
        "emergency",           # 긴급 상황
        "action required",     # 조치 필요
        "please respond",      # 답변 요청
        "respond immediately", # 즉시 응답 요청
        "by today",            # 오늘 안에
        "important",           # 중요
        "high priority",       # 높은 우선순위
        "time sensitive",      # 시간 민감
        "today",               # 오늘
        "tomorrow morning",    # 내일 아침
        "need your response",  # 답변 필요
    ]

    text_lower = text.lower()

    for keyword in urgent_keywords:
        if keyword in text_lower:
            return 1

    return 0


def main():
    df = pd.read_csv(INPUT_CSV)

    rows = []

    total_count = len(df)

    print(f"총 이메일 개수: {total_count}")
    print("전처리 시작...\n")

    for idx, row in df.iterrows():

        # 현재 진행 상황 출력
        print(f"[{idx + 1}/{total_count}] 현재 이메일 처리중...")

        raw_message = row["message"]

        try:
            subject, body = extract_subject_body(raw_message)

            full_text = f"[SUBJECT] {subject} [BODY] {body}"
            full_text = clean_text(full_text)

            if len(full_text) < 20:
                continue

            label = create_urgent_label(full_text)

            rows.append({
                "text": full_text,
                "label": label
            })

            # 100개마다 진행 상황 출력
            if len(rows) % 100 == 0:
                print(f"\n{len(rows)}개 처리 완료\n")

        except Exception as e:
            print(f"에러 발생: {e}")
            continue

    result_df = pd.DataFrame(rows)

    result_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n전처리 완료")
    print(f"저장 파일: {OUTPUT_CSV}")
    print(f"총 데이터 개수: {len(result_df)}")

    print("\n라벨 분포:")
    print(result_df["label"].value_counts())


if __name__ == "__main__":
    main()