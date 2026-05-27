# 한국어 번역 이메일 10000개로 최종 긴급도 분류 모델 학습
# enron_ko_10000.csv 파일을 이용해
# 한국어 이메일이 긴급인지 비긴급인지 분류하는 BERT 모델을 학습한다.

import pandas as pd
import numpy as np

# HuggingFace Dataset 형식으로 변환하기 위한 라이브러리
from datasets import Dataset

# 학습 데이터와 테스트 데이터를 나누기 위한 함수
from sklearn.model_selection import train_test_split

# 모델 성능 평가 지표
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# HuggingFace Transformers 라이브러리
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

# 사용할 한국어 사전학습 모델
# KLUE-BERT는 한국어 데이터로 사전학습된 BERT 계열 모델이다.
MODEL_NAME = "klue/bert-base"

# 번역 완료된 한국어 이메일 데이터 파일
INPUT_CSV = "enron_ko_10000.csv"

# 모델 입력으로 사용할 한국어 이메일 컬럼
TEXT_COLUMN = "text_ko"

# 정답 라벨 컬럼
# 0 = 비긴급, 1 = 긴급
LABEL_COLUMN = "label"

# 학습 완료된 최종 모델이 저장될 폴더
OUTPUT_DIR = "./final_korean_urgency_model"

# BERT가 한 번에 처리할 최대 토큰 길이
MAX_LENGTH = 256

# 전체 학습 데이터를 몇 번 반복해서 학습할지 설정
EPOCHS = 3

# 한 번에 학습할 데이터 개수
BATCH_SIZE = 8

# 학습률
# 값이 너무 크면 학습이 불안정하고, 너무 작으면 학습이 느리다.
LEARNING_RATE = 2e-5


# 모델 평가 함수
def compute_metrics(eval_pred):

    # logits: 모델이 출력한 각 클래스 점수
    # labels: 실제 정답 라벨
    logits, labels = eval_pred

    # 가장 점수가 높은 클래스를 예측값으로 선택
    predictions = np.argmax(logits, axis=-1)

    # precision, recall, f1-score 계산
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )

    # accuracy 계산
    accuracy = accuracy_score(labels, predictions)

    # Trainer가 출력할 평가 지표 반환
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


print("CSV 읽는 중...")

# CSV 파일 읽기
df = pd.read_csv(INPUT_CSV)

# 필요한 컬럼만 선택하고 결측치 제거
df = df[[TEXT_COLUMN, LABEL_COLUMN]].dropna()

# 텍스트 컬럼은 문자열로 변환
df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)

# 라벨 컬럼은 정수형으로 변환
df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)

# 데이터 기본 정보 출력
print("전체 데이터 개수:", len(df))
print("라벨 분포:")
print(df[LABEL_COLUMN].value_counts())


# 학습 데이터와 테스트 데이터 분리
train_df, test_df = train_test_split(
    df,

    # 전체 데이터 중 20%를 테스트 데이터로 사용
    test_size=0.2,

    # 매번 같은 방식으로 나누기 위한 랜덤 시드
    random_state=42,

    # 긴급/비긴급 비율이 train/test에 비슷하게 유지되도록 설정
    stratify=df[LABEL_COLUMN],
)

print("학습 데이터:", len(train_df))
print("테스트 데이터:", len(test_df))


print("Tokenizer 로딩 중...")

# KLUE-BERT tokenizer 로딩
# 문장을 BERT가 이해할 수 있는 숫자 token id로 바꾼다.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# 텍스트를 BERT 입력 형태로 변환하는 함수
def tokenize_function(batch):

    return tokenizer(
        batch[TEXT_COLUMN],

        # 모든 문장을 같은 길이로 맞추기
        padding="max_length",

        # 최대 길이를 넘는 문장은 자르기
        truncation=True,

        # 최대 토큰 길이
        max_length=MAX_LENGTH,
    )


# pandas DataFrame을 HuggingFace Dataset으로 변환
train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))


print("토큰화 진행 중...")

# 학습 데이터 토큰화
train_dataset = train_dataset.map(tokenize_function, batched=True)

# 테스트 데이터 토큰화
test_dataset = test_dataset.map(tokenize_function, batched=True)


# Trainer는 정답 라벨 컬럼명을 labels로 인식한다.
# 따라서 label 컬럼명을 labels로 변경한다.
train_dataset = train_dataset.rename_column(LABEL_COLUMN, "labels")
test_dataset = test_dataset.rename_column(LABEL_COLUMN, "labels")


# PyTorch tensor 형식으로 사용할 컬럼 지정
train_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "labels"],
)

test_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "labels"],
)


print("모델 로딩 중...")

# 문장 분류용 KLUE-BERT 모델 로딩
# num_labels=2는 비긴급/긴급 두 클래스를 의미한다.
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
)


# 학습 설정 정의
training_args = TrainingArguments(

    # 모델 저장 위치
    output_dir=OUTPUT_DIR,

    # epoch마다 평가 수행
    eval_strategy="epoch",

    # epoch마다 모델 저장
    save_strategy="epoch",

    # 학습률
    learning_rate=LEARNING_RATE,

    # 학습 batch size
    per_device_train_batch_size=BATCH_SIZE,

    # 평가 batch size
    per_device_eval_batch_size=BATCH_SIZE,

    # epoch 수
    num_train_epochs=EPOCHS,

    # 과적합 방지를 위한 weight decay
    weight_decay=0.01,

    # 로그 저장 위치
    logging_dir="./logs/final_korean_model",

    # 50 step마다 로그 출력
    logging_steps=50,

    # 평가 결과가 가장 좋은 모델을 마지막에 불러오기
    load_best_model_at_end=True,

    # 가장 좋은 모델을 고를 기준
    metric_for_best_model="f1",

    # 저장할 checkpoint 개수 제한
    save_total_limit=2,
)


# Trainer 생성
# Trainer는 학습, 평가, 저장을 자동으로 관리한다.
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)


print("학습 시작...")

# 모델 학습 시작
trainer.train()


print("최종 평가 중...")

# 테스트 데이터 기준 최종 평가
results = trainer.evaluate()

# 평가 결과 출력
print(results)


print("모델 저장 중...")

# 학습된 모델 저장
trainer.save_model(OUTPUT_DIR)

# tokenizer도 함께 저장해야 나중에 예측할 때 사용 가능하다.
tokenizer.save_pretrained(OUTPUT_DIR)


print("학습 완료")
print(f"최종 모델 저장 위치: {OUTPUT_DIR}")