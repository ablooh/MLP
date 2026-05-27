import pandas as pd
# 입력 / 출력 파일 설정

# 원본 전처리 데이터
INPUT_CSV = "enron_preprocessed.csv"

# Balance 처리 후 저장 파일
OUTPUT_CSV = "enron_balanced.csv"

# CSV 파일 읽기

print("CSV 파일 읽는 중...")

df = pd.read_csv(INPUT_CSV)

print("CSV 읽기 완료\n")

# 라벨 분포 확인
print("라벨 분포 확인 중...")

# 긴급 이메일(label = 1)
urgent_df = df[df["label"] == 1]

# 비긴급 이메일(label = 0)
normal_df = df[df["label"] == 0]

# 현재 데이터 개수 출력
print(f"긴급 이메일 개수: {len(urgent_df)}")
print(f"비긴급 이메일 개수: {len(normal_df)}\n")

# 비긴급 데이터 샘플링
print("비긴급 데이터 샘플링 중...")

# 비긴급 데이터가 너무 많기 때문에
# 긴급 데이터 개수와 동일한 수만큼 랜덤 추출
normal_sampled = normal_df.sample(

    # 긴급 데이터 개수만큼 추출
    n=len(urgent_df),

    # 항상 같은 랜덤 결과 유지
    random_state=42
)

print("샘플링 완료\n")

# 긴급 + 비긴급 데이터 병합
print("데이터 병합 및 셔플 중...")

# 긴급 데이터와 샘플링된 비긴급 데이터 합치기
balanced_df = pd.concat([
    urgent_df,
    normal_sampled
])

# 데이터 섞기 (Shuffle)
# 긴급 / 비긴급 데이터가 섞이도록 랜덤 셔플
balanced_df = balanced_df.sample(

    # 전체 데이터 비율 유지
    frac=1,

    # 항상 동일한 셔플 결과 유지
    random_state=42

# index 초기화
).reset_index(drop=True)

print("셔플 완료\n")

print("CSV 저장 중...")

balanced_df.to_csv(

    OUTPUT_CSV,

    # index 컬럼 제거
    index=False,

    # 한글 깨짐 방지
    encoding="utf-8-sig"
)


# 결과 출력
print("\n균형 데이터 생성 완료")

print("\n최종 라벨 분포:")

print(balanced_df["label"].value_counts())

print(f"\n저장 파일: {OUTPUT_CSV}")

print(f"총 데이터 개수: {len(balanced_df)}")