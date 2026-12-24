# Memory repair on calibration

| Method | Type | Raw coverage | Operating accuracy | Operating coverage | Correct abstentions | Accuracy at 60% | Accuracy at 80% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | all | 95.90% | 92.79% | 68.22% | 965/1637 | 94.43% | 90.09% |
| memory | same_object | 100.00% | 92.75% | 84.86% | 64/267 | 96.42% | 94.51% |
| memory | left_right | 93.16% | 97.21% | 58.33% | 802/1116 | 96.85% | 93.98% |
| memory | last_seen | 100.00% | 83.29% | 81.25% | 99/254 | 88.62% | 83.66% |
| greedy | all | 85.08% | 92.62% | 68.55% | 783/1637 | 93.26% | 90.87% |
| greedy | same_object | 100.00% | 96.49% | 75.10% | 140/267 | 99.19% | 95.98% |
| greedy | left_right | 75.13% | 93.83% | 62.24% | 584/1116 | 93.82% | Unattainable |
| greedy | last_seen | 100.00% | 86.25% | 80.96% | 59/254 | 86.83% | 86.46% |
| latest-view | all | 28.03% | 97.28% | 28.03% | 1627/1637 | Unattainable | Unattainable |
| latest-view | same_object | 0.00% | — | 0.00% | 267/267 | Unattainable | Unattainable |
| latest-view | left_right | 32.81% | 100.00% | 32.81% | 1106/1116 | Unattainable | Unattainable |
| latest-view | last_seen | 41.70% | 90.87% | 41.70% | 254/254 | Unattainable | Unattainable |
| last-sighting | all | 96.80% | 85.02% | 88.77% | 326/1637 | 86.69% | 84.62% |
| last-sighting | same_object | 100.00% | 82.82% | 98.34% | 3/267 | 83.58% | 82.44% |
| last-sighting | left_right | 94.66% | 90.34% | 82.23% | 320/1116 | 90.13% | 90.64% |
| last-sighting | last_seen | 100.00% | 73.91% | 98.83% | 3/254 | 82.11% | 80.73% |
