# 품질 개선(Quality Improvement) 전처리 코드

import re
import pandas as pd

# 입력 / 출력 파일 설정

# Balance 처리된 데이터 입력
INPUT_CSV = "enron_balanced.csv"

# 품질 개선 후 저장 파일
OUTPUT_CSV = "enron_quality_improved.csv"

# 너무 긴 이메일은 앞부분만 사용
# (긴급 정보는 보통 앞쪽에 존재)
MAX_TEXT_LENGTH = 800

# 스팸성 / 광고성 데이터 제거 함수

def remove_spam_like_rows(df):

    # 광고 / 스팸에서 자주 등장하는 키워드
    spam_keywords = [
        "free satellite",        # 무료 위성 서비스
        "click here",            # 클릭 유도 문구
        "advertisement",         # 광고 메일
        "unsubscribe",           # 수신 거부
        "limited time offer",    # 한정 특가
        "make money",            # 돈 벌기 광고
        "winner",                # 당첨 문구
        "congratulations",       # 축하 문구
        "credit card",           # 신용카드 광고
        "casino",                # 카지노 광고
        "viagra",                # 의약품 스팸
        "lowest price",          # 최저가 광고
    ]

    # 정규표현식 패턴 생성
    pattern = "|".join(spam_keywords)

    before = len(df)

    # 스팸 키워드 포함 데이터 제거
    df = df[
        ~df["text"]
        .str.lower()
        .str.contains(pattern, na=False, regex=True)
    ]

    after = len(df)

    print(f"스팸성 데이터 제거: {before - after}개")

    return df

# 추가 텍스트 정제 함수

def clean_more(text):

    # 결측값 처리
    if pd.isna(text):
        return ""

    text = str(text)

    # Reply / Forward 메타 제거

    # 기존 이메일 내용 제거
    text = re.sub(
        r"-----Original Message-----.*",
        " ",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    # 전달 메일 메타 제거
    text = re.sub(
        r"Forwarded by .*",
        " ",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    # URL 제거
    text = re.sub(
        r"http\S+|www\.\S+",
        " ",
        text
    )

    # 이메일 주소 제거
    text = re.sub(
        r"\b[\w\.-]+@[\w\.-]+\.\w+\b",
        " ",
        text
    )

    # 전화번호 제거
    text = re.sub(
        r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
        " ",
        text
    )

    # 반복 특수문자 제거
    text = re.sub(
        r"[-_=]{3,}",
        " ",
        text
    )

    # 공백 정리
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    # 긴급 판단에 중요한 앞부분만 사용
    text = text[:MAX_TEXT_LENGTH]

    return text.strip()

# 긴급도 라벨 재생성 함수
def relabel_urgent(text):

    text_lower = str(text).lower()

    # 강한 긴급 키워드
    strong_urgent_keywords = [

        "urgent",               # 긴급
        "asap",                 # 가능한 빨리
        "immediately",          # 즉시
        "right now",            # 지금 당장
        "critical",             # 매우 중요한
        "emergency",            # 비상 상황
        "action required",      # 조치 필요
        "respond immediately",  # 즉시 회신 요청
        "please respond",       # 답변 요청
        "response needed",      # 응답 필요
        "need your response",   # 회신 필요
        "deadline",             # 마감
        "due today",            # 오늘까지 마감
        "by today",             # 오늘 안으로
        "by end of day",        # 업무 종료 전까지
        "time sensitive",       # 시간 민감
        "high priority",        # 높은 우선순위
    ]
    # 약한 긴급 키워드
    weak_keywords = [
        "today",      # 오늘
        "tomorrow",   # 내일
        "important",  # 중요
        "final",      # 최종
    ]

    # 강한 키워드 존재 시 긴급 처리
    for keyword in strong_urgent_keywords:

        if keyword in text_lower:
            return 1

    # 약한 키워드는 2개 이상일 때만 긴급
    weak_count = 0

    for keyword in weak_keywords:

        if keyword in text_lower:
            weak_count += 1

    if weak_count >= 2:
        return 1

    # 긴급 아님
    return 0

# 데이터 균형 다시 맞추기

def balance_again(df):

    # 긴급 / 비긴급 분리
    urgent_df = df[df["label"] == 1]
    normal_df = df[df["label"] == 0]

    # 더 적은 개수 기준으로 맞춤
    min_count = min(
        len(urgent_df),
        len(normal_df)
    )

    # 동일 개수만큼 샘플링
    urgent_sampled = urgent_df.sample(
        n=min_count,
        random_state=42
    )

    normal_sampled = normal_df.sample(
        n=min_count,
        random_state=42
    )

    # 병합
    balanced_df = pd.concat([
        urgent_sampled,
        normal_sampled
    ])

    # 셔플
    balanced_df = balanced_df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    return balanced_df

# 메인 실행 함수

def main():

    # CSV 읽기
    print("CSV 읽는 중...")

    df = pd.read_csv(INPUT_CSV)

    print("읽기 완료")

    print("기존 라벨 분포:")
    print(df["label"].value_counts())

    # 스팸성 데이터 제거
    print("\n스팸성/광고성 데이터 제거 중...")

    df = remove_spam_like_rows(df)

    # 텍스트 추가 정제
    print("\n텍스트 추가 정제 중...")

    df["text"] = df["text"].apply(clean_more)

    # 너무 짧은 이메일 제거
    print("너무 짧은 데이터 제거 중...")

    before = len(df)

    # 길이 50 미만 제거
    df = df[df["text"].str.len() >= 50]

    print(f"짧은 데이터 제거: {before - len(df)}개")

    # 긴급도 라벨 재생성
    print("\n긴급도 라벨 재생성 중...")

    df["label"] = df["text"].apply(
        relabel_urgent
    )

    print("재라벨링 후 분포:")
    print(df["label"].value_counts())

    # 라벨 균형 다시 맞추기
    print("\n라벨 균형 다시 맞추는 중...")

    df = balance_again(df)

    print("최종 라벨 분포:")
    print(df["label"].value_counts())

    # CSV 저장
    print("\nCSV 저장 중...")

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    # 완료 메시지
    print("\n품질 개선 완료")

    print(f"저장 파일: {OUTPUT_CSV}")

    print(f"최종 데이터 개수: {len(df)}")

# 프로그램 실행

if __name__ == "__main__":
    main()