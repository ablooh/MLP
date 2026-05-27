# 한국어 모델 비교 코드
# 같은 한국어 번역 데이터셋으로 KLUE-BERT와 KoELECTRA 성능을 비교한다.

import pandas as pd
import numpy as np

from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

# 비교할 한국어 모델 목록
EXPERIMENTS = [
    {
        "name": "klue_bert",
        "model": "klue/bert-base",
        "output_dir": "./model_klue_bert",
    },
    {
        "name": "koelectra",
        "model": "monologg/koelectra-base-v3-discriminator",
        "output_dir": "./model_koelectra",
    },
]

# 입력 데이터
INPUT_CSV = "enron_ko_10000.csv"

# 사용할 컬럼
TEXT_COLUMN = "text_ko"
LABEL_COLUMN = "label"

# 공통 학습 설정
MAX_LENGTH = 256
EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 2e-5

all_results = []


# 성능 평가 함수
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )

    accuracy = accuracy_score(labels, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# 데이터 읽기
print("CSV 읽는 중...")
df = pd.read_csv(INPUT_CSV)

# 필요한 컬럼만 사용
df = df[[TEXT_COLUMN, LABEL_COLUMN]].dropna()

# 타입 정리
df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)

print("전체 데이터 개수:", len(df))
print("라벨 분포:")
print(df[LABEL_COLUMN].value_counts())

# train/test 분리
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df[LABEL_COLUMN],
)

print("학습 데이터:", len(train_df))
print("테스트 데이터:", len(test_df))


# 하나의 모델 실험 실행
def run_experiment(exp):
    print("\n실험 시작:", exp["name"])
    print("사용 모델:", exp["model"])

    # 모델별 tokenizer 로딩
    tokenizer = AutoTokenizer.from_pretrained(exp["model"])

    # 텍스트를 모델 입력 형태로 변환
    def tokenize_function(batch):
        return tokenizer(
            batch[TEXT_COLUMN],
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )

    # Dataset 변환
    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))

    # 토큰화
    print("토큰화 진행 중...")
    train_dataset = train_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)

    # Trainer가 인식하도록 label 컬럼명을 labels로 변경
    train_dataset = train_dataset.rename_column(LABEL_COLUMN, "labels")
    test_dataset = test_dataset.rename_column(LABEL_COLUMN, "labels")

    # PyTorch tensor 형식 지정
    train_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )

    test_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )

    # 분류 모델 로딩
    print("모델 로딩 중...")
    model = AutoModelForSequenceClassification.from_pretrained(
        exp["model"],
        num_labels=2,
    )

    # 학습 설정
    training_args = TrainingArguments(
        output_dir=exp["output_dir"],
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        logging_dir=f"./logs/{exp['name']}",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=1,
    )

    # Trainer 생성
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    # 학습
    print("학습 시작...")
    trainer.train()

    # 평가
    print("최종 평가 중...")
    result = trainer.evaluate()

    # 모델 저장
    trainer.save_model(exp["output_dir"])
    tokenizer.save_pretrained(exp["output_dir"])

    # 결과 정리
    result_row = {
        "experiment": exp["name"],
        "model": exp["model"],
        "data_count": len(df),
        "accuracy": result.get("eval_accuracy"),
        "precision": result.get("eval_precision"),
        "recall": result.get("eval_recall"),
        "f1": result.get("eval_f1"),
    }

    print("실험 결과:")
    print(result_row)

    return result_row


# KLUE-BERT, KoELECTRA 순서대로 실행
for exp in EXPERIMENTS:
    result = run_experiment(exp)
    all_results.append(result)

# 비교 결과 저장
result_df = pd.DataFrame(all_results)

result_df.to_csv(
    "korean_model_comparison_results.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\n한국어 모델 비교 완료")
print("결과 저장 파일: korean_model_comparison_results.csv")
print(result_df)