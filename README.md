# [Robust Unlearnable Examples (ICLR 2022)]
- Docs : https://openreview.net/forum?id=baUQQPwQiAg
- Source Code : https://github.com/fshp971/robust-unlearnable-examples

---

## 🔍 목적
공개 데이터가 무단으로 딥러닝 모델 학습에 사용되는 것을 방지하기 위해, 학습 불가능한(Unlearnable) 데이터를 생성하는 기술

## 🚀 핵심 기술
| 기술 | 설명 |
| --- | --- |
| Error-Minimizing Noise (EM)	| 학습 손실을 최소화하는 노이즈를 추가하여 모델이 데이터에서 정보를 학습하지 못하게 함 |
| Adversarial Training	| 적대적 예제를 통해 모델의 강건성을 높이는 학습 방식. EM은 이에 취약함 |
| Robust Error-Minimizing Noise (REM)	| 적대적 학습에서도 학습 손실을 줄이는 새로운 노이즈, EM의 한계를 극복함 |
| Expectation Over Transformation (EOT)	| 데이터 변형에 대한 기대값을 고려하여 REM의 안정성을 높이는 기법 |

## 🧩 알고리즘 구조
### 1. 기본 목표
모델이 데이터에서 의미 있는 정보를 학습하지 못하도록 학습 손실을 최소화하는 노이즈를 생성

### 2. 최적화 문제 (Min-Min-Max)
```text
min_u E_t [ max_a L(f(t(x + u) + a), y) ]
```
- u: 방어용 노이즈 (defensive perturbation)
- a: 적대적 노이즈 (adversarial perturbation)
- t: 데이터 변형 함수 (e.g., flip, crop)
- f: 모델
- L: 손실 함수

### 3. PGD 기반 최적화
- 내부 min/max 문제는 PGD(Projected Gradient Descent)를 통해 해결
- EOT를 적용하여 다양한 변형에 대해 평균적인 손실을 최소화

### 4. REM 생성 절차
1. 소스 모델 f 학습
2. 방어 노이즈 u 생성 (PGD로 최적화)
3. 적대적 노이즈 a에 대해 손실 최대화
4. 전체 손실에 대해 u를 다시 최적화
5. 최종 REM 적용된 데이터 생성

## 📊 실험 결과 요약
CIFAR-10, CIFAR-100, ImageNet Subset에서 REM은 EM, TAP, NTGA보다 우수한 보호 성능을 보임

다양한 모델(VGG, ResNet, DenseNet 등)에서도 일관된 효과

부분적으로만 REM을 적용해도 학습 성능 저하 유도 가능

---
## 테스트 방법
1. input에 .wav 음원 넣기
2. soundcloak.py에서 INPUT_PATH, OUTPUT_PATH 수정 (혹은 커스텀)
3. soundcloak.py 실행