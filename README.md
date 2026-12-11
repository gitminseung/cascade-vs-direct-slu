# Cascade vs Direct
### Korean Spoken Intent Recognition

Speech Recognition Challenge 2026 (Ajou University) — Team 14 · 김민승 (202020760)

음성 명령의 **의도(intent)**를 알아내기 위해 꼭 음성을 텍스트로 받아 적어야 할까?
이 챌린지는 한국어 스마트 스피커 명령 60종에 대해

- **Cascade** — Whisper ASR → 텍스트 의도 분류기
- **Direct** — 전사 없이 오디오 인코더 → 의도 분류

두 방식을 **같은 평가셋·같은 GPU·같은 지표**(정확도, Macro-F1, ECE, 지연시간)로 비교합니다.

## Repository layout

```
common.py                      공통 경로, 정규화, ECE
data/
  prepare_data.py              데이터 분할 생성 (speaker-disjoint)
  labels.json                  60개 intent 라벨
  eval/eval.jsonl, eval/audio/ ★ 평가용 데이터셋 (레포에 포함)
baseline/
  train_text_clf.py            Cascade 2단계 텍스트 분류기 (KLUE-RoBERTa-base)
  cascade.py                   Cascade 추론 (Whisper → 분류기), --oracle 지원
  direct_model.py              Direct 모델 (frozen Whisper encoder + attentive pooling)
  train_direct.py              Direct head 학습
  direct_infer.py              Direct 추론
method/                       ★ 제안 방법 (최종)
  augment.py                   음성 어그멘테이션 (속도 0.9/1.0/1.1, 백색잡음 SNR 10~25dB, 게인 ±6dB)
  train_direct_plus.py         Direct + 어그멘테이션 + 텍스트→음성 지식 증류 (4개 변형 × 3 seed)
  hybrid.py                    확률 기반 하이브리드 (Direct 확신 낮으면 Cascade로 넘김)
  noise_summary.py             잡음 강건성 결과 정리
  voice_demo.py                본인 목소리 데모 + attention 가중치 시각화
  plots.py                     결과 그래프
evaluation/
  evaluate.py                  지표 계산 (Acc, Macro-F1, ECE, Latency, CER)
  make_leaderboard.py          리더보드 생성 + 제출 HTML 자동 갱신
notebooks/run_all_colab.ipynb  베이스라인 재현 (Proposal)
notebooks/run_final_colab.ipynb 최종 실험 전체 재현 (베이스라인 + 제안 방법)
run_all.sh                     베이스라인 파이프라인
```

## Dataset

| Split | Source | Size | Use |
|---|---|---|---|
| Text train | MASSIVE 1.1 ko-KR `train` | 11,514 utt. (text) | Cascade 분류기 학습 |
| Text dev | MASSIVE 1.1 ko-KR `dev` − eval IDs | ≈1.4k utt. (text) | 분류기 모델 선택 |
| Audio train | Speech-MASSIVE ko-KR `validation`, ~70% of speakers | ≈1.4k utt. | Direct head 학습 |
| **Eval** | Speech-MASSIVE ko-KR `validation`, ~30% of speakers | ≈0.6k utt. | **모든 시스템 평가** |

- 평가셋은 학습 오디오와 **화자가 겹치지 않도록** 분할 (seed 42)
- 평가 발화의 정답 텍스트는 어떤 학습·모델 선택 단계에도 쓰이지 않음
- 정확한 발화 수/화자 수는 `python data/prepare_data.py` 실행 로그에 출력됨
- License: Speech-MASSIVE / MASSIVE — CC BY-NC-SA 4.0 (비상업적 교육 목적 사용)

## Systems (baselines)

| ID | Track | Pipeline |
|---|---|---|
| `oracle_text` | Reference | 정답 텍스트 → KLUE-RoBERTa (ASR 오류가 없을 때의 상한) |
| `cascade_whisper-small` | Cascade | Whisper-small (ko, greedy) → KLUE-RoBERTa |
| `cascade_whisper-large-v3-turbo` | Cascade | Whisper-large-v3-turbo → KLUE-RoBERTa |
| `direct_whisper-small` | Direct | Whisper-small encoder (frozen) + attentive pooling head |

## Proposed method (Final)

| 구성 | 내용 |
|---|---|
| **Data augmentation** | 학습 음성 1,204개마다 변형본 3개 추가 (속도 ×0.9/1.0/1.1, 백색잡음 SNR 10~25 dB 확률 0.8, 게인 ±6 dB) → 약 4.8천 개 |
| **Knowledge distillation** | teacher = MASSIVE 텍스트로 학습한 KLUE-RoBERTa, 각 학습 발화의 정답 텍스트에 대한 확률 분포(T=2)를 Direct가 따라 학습. loss = 0.5·CE + 0.5·T²·KL |
| **Hybrid routing** | Direct의 top-1 확률 ≥ τ 이면 Direct 결과 사용, 아니면 Cascade(turbo)로 넘김. τ는 Cascade 대비 정확도 하락 1%p 이내에서 평균 지연이 가장 작은 값 |
| **평가 보강** | 모든 Direct 변형은 seed 3개(42/43/44)의 평균±표준편차, 백색잡음(SNR 20/10/0 dB) 강건성, 본인 목소리 데모 |

Direct 변형들은 베이스라인과 **같은 인코더·같은 헤드 크기**라서 계산량이 같습니다. 그래서 지연시간은 베이스라인 Direct에서 잰 발화별 값을 그대로 씁니다.

## Metrics

| Metric | 설명 |
|---|---|
| **Accuracy ↑** (primary) | top-1 intent 정확도 |
| Macro-F1 ↑ | 평가셋에 등장한 intent별 F1 평균 |
| ECE ↓ | 15-bin expected calibration error (top-1 confidence) |
| Latency ↓ | 발화당 end-to-end 지연 median/p90 (batch 1, fp16, 동일 GPU) |
| CER ↓ | Cascade의 ASR 문자 오류율 (공백·문장부호 제거) |

순위는 Accuracy, 동점이면 median latency 기준. Oracle은 순위에서 제외.

## Reproduce

Colab: `notebooks/run_final_colab.ipynb` 를 열고 T4 GPU로 순서대로 실행 (베이스라인 + 제안 방법 전체, 약 1시간). 중간 결과는 Google Drive `asr_final/` 에 저장되어 런타임이 끊겨도 이어서 실행됩니다.

로컬 GPU:

```bash
pip install -r requirements.txt
bash run_all.sh                       # data → train → infer → evaluate → leaderboard
# 제출 페이지의 리더보드 자동 갱신
python evaluation/make_leaderboard.py --html path/to/Team_KimMinseung_202020760.html
```

## References

1. B. Lee et al., *Speech-MASSIVE: A Multilingual Speech Dataset for SLU and Beyond*, Interspeech 2024.
2. J. FitzGerald et al., *MASSIVE: A 1M-Example Multilingual NLU Dataset with 51 Typologically-Diverse Languages*, ACL 2023.
3. A. Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper), ICML 2023.
4. S. Park et al., *KLUE: Korean Language Understanding Evaluation*, NeurIPS Datasets & Benchmarks 2021.
5. C. Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
6. G. Hinton et al., *Distilling the Knowledge in a Neural Network*, NIPS Deep Learning Workshop 2015.
7. *Speech to Text Adaptation: Towards an Efficient Cross-Modal Distillation*, arXiv:2005.08213, 2020.
8. T. Ko et al., *Audio Augmentation for Speech Recognition*, Interspeech 2015.
9. V. Srivastav et al., *Open ASR Leaderboard*, arXiv:2510.06961, 2025.
