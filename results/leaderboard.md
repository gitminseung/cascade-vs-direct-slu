| Rank | System | Track | Acc ↑ | Macro-F1 ↑ | ECE ↓ | Latency mean (ms) ↓ | Latency median (ms) ↓ | CER ↓ |
|---|---|---|---|---|---|---|---|---|
| 1 | Whisper-large-v3-turbo → KLUE-RoBERTa | Cascade | 0.8532 | 0.8066 | 0.0244 | 268.9 | 262.0 | 0.0528 |
| 2 | Confidence-gated hybrid (Direct+aug+KD → Cascade-turbo) | Hybrid | 0.8446 | 0.8057 | 0.0548 | 153.8 | 49.6 | — |
| 3 | Whisper-small → KLUE-RoBERTa | Cascade | 0.8273 | 0.7814 | 0.0361 | 212.0 | 197.7 | 0.0995 |
| 4 | Direct + augmentation + distillation | Proposed | 0.7122 | 0.6385 | 0.1056 | 44.8 | 43.7 | — |
| 5 | Direct + text-to-audio distillation | Proposed | 0.6849 | 0.6082 | 0.0509 | 44.8 | 43.7 | — |
| 6 | Direct + data augmentation | Proposed | 0.6647 | 0.6100 | 0.0866 | 44.8 | 43.7 | — |
| 7 | Whisper-small encoder + attentive pooling | Direct | 0.6633 | 0.5811 | 0.0728 | 44.8 | 43.7 | — |
| ref | Gold transcript → KLUE-RoBERTa | Oracle | 0.8791 | 0.8234 | 0.0377 | 10.0 | 10.1 | — |
