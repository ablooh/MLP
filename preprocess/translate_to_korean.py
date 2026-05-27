# 영어 이메일 → 한국어 번역 데이터셋 생성 코드

import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 입력 / 출력 파일 설정

# 품질 개선된 영어 이메일 데이터셋
INPUT_CSV = "enron_quality_improved.csv"
# 번역 완료 후 저장될 한국어 데이터셋
OUTPUT_CSV = "enron_ko_10000.csv"
# 사용할 번역 모델
MODEL_NAME = "facebook/nllb-200-distilled-600M"
# 번역할 데이터 개수
SAMPLE_SIZE = 10000
# 너무 긴 이메일은 앞부분만 사용
MAX_TEXT_LENGTH = 800
# 몇 개마다 중간 저장할지 설정
SAVE_EVERY = 100

# 번역 모델 로딩
print("번역 모델 로딩 중...")

# 토크나이저 로딩
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# 번역 모델 로딩
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# GPU 사용 가능 여부 확인
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 모델을 GPU 또는 CPU로 이동
model.to(device)

print(f"사용 디바이스: {device}")

# CSV 파일 읽기

print("\nCSV 읽는 중...")

df = pd.read_csv(INPUT_CSV)

# 전체 데이터 중 랜덤 10000개만 추출
df = df.sample(
    SAMPLE_SIZE,
    random_state=42
).reset_index(drop=True)

# 기존 번역 파일 존재 여부 확인

if os.path.exists(OUTPUT_CSV):

    print("기존 번역 파일 발견. 이어서 진행합니다.")

    # 기존 번역 파일 읽기
    df = pd.read_csv(OUTPUT_CSV)

    # text_ko 컬럼이 없으면 생성
    if "text_ko" not in df.columns:
        df["text_ko"] = ""

else:

    print("새 번역 파일을 생성합니다.")

    # 한국어 번역 결과 저장 컬럼 생성
    df["text_ko"] = ""

print(f"총 번역 대상: {len(df)}개")

# 텍스트 번역 함수
def translate_text(text):

    try:
        # 문자열 변환
        text = str(text)
        # 너무 긴 문장은 잘라냄
        text = text[:MAX_TEXT_LENGTH]
        # 토큰화 진행
        inputs = tokenizer(

            text,
            # PyTorch tensor 형식 사용
            return_tensors="pt",
            # 긴 문장 자동 자르기
            truncation=True,
            # 최대 토큰 길이
            max_length=512,
            # 패딩 적용
            padding=True
        )

        # GPU / CPU 이동
        inputs = {
            k: v.to(device)
            for k, v in inputs.items()
        }

        # 번역 생성
        translated = model.generate(

            **inputs,
            # 한국어 출력 강제
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(
                "kor_Hang"
            ),
            # 최대 출력 길이
            max_length=512
        )
        # 토큰 → 문자열 디코딩
        result = tokenizer.decode(

            translated[0],

            # 특수 토큰 제거
            skip_special_tokens=True
        )

        return result

    except Exception as e:

        print(f"번역 실패: {e}")

        return ""

# 번역 시작
print("\n번역 시작...\n")

for idx in range(len(df)):

    # 이미 번역된 데이터 확인
    current_translation = str(
        df.loc[idx, "text_ko"]
    )

    # 이미 번역된 경우 건너뜀
    if (
        current_translation.strip()
        and current_translation.lower() != "nan"
    ):
        continue

    print(f"{idx + 1} / {len(df)} 번역 중...")

    # 영어 이메일 텍스트 가져오기
    text = df.loc[idx, "text"]

    # 번역 수행
    translated_text = translate_text(text)

    # 번역 결과 저장
    df.loc[idx, "text_ko"] = translated_text

    print(f"{idx + 1} / {len(df)} 번역 완료")

    # 일정 개수마다 중간 저장
    if (idx + 1) % SAVE_EVERY == 0:

        df.to_csv(

            OUTPUT_CSV,

            index=False,

            encoding="utf-8-sig"
        )

        print(f"{idx + 1}개 중간 저장 완료")

# 최종 CSV 저장
print("\nCSV 저장 중...")

df.to_csv(

    OUTPUT_CSV,

    index=False,

    encoding="utf-8-sig"
)

# 완료 메시지
print("\n번역 완료")

print(f"저장 파일: {OUTPUT_CSV}")