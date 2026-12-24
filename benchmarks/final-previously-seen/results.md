# Frozen evaluation on previously seen dev

Strict accuracy counts every answered unanswerable query as wrong. Both metrics divide by answered queries.

| Method | Type | Operating strict / label accuracy | Raw coverage | Operating coverage | Correct abstentions | At 60% strict / label | At 80% strict / label |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | all | 77.12% / 93.74% | 96.41% | 65.55% | 1126/1819 | 80.79% / 94.69% | 68.51% / 90.41% |
| memory | same_object | 79.66% / 96.37% | 100.00% | 75.39% | 141/292 | 89.76% / 99.02% | 75.73% / 95.98% |
| memory | left_right | 78.63% / 97.49% | 94.01% | 56.97% | 868/1242 | 76.57% / 96.85% | 65.91% / 94.06% |
| memory | last_seen | 71.58% / 83.45% | 100.00% | 81.45% | 117/285 | 84.55% / 88.13% | 72.32% / 83.78% |
| greedy | all | 70.99% / 92.63% | 84.88% | 68.34% | 865/1819 | 72.36% / 92.77% | 66.97% / 90.50% |
| greedy | same_object | 80.98% / 97.07% | 100.00% | 73.44% | 154/292 | 90.24% / 99.02% | 75.73% / 96.22% |
| greedy | left_right | 67.64% / 94.38% | 74.80% | 62.57% | 634/1242 | 68.00% / 94.25% | Unattainable |
| greedy | last_seen | 69.70% / 84.48% | 100.00% | 80.57% | 77/285 | 70.73% / 84.88% | 69.63% / 84.39% |
| latest-view | all | 96.23% / 96.79% | 27.97% | 27.97% | 1811/1819 | Unattainable | Unattainable |
| latest-view | same_object | — / — | 0.00% | 0.00% | 292/292 | Unattainable | Unattainable |
| latest-view | left_right | 99.21% / 100.00% | 32.94% | 32.94% | 1234/1242 | Unattainable | Unattainable |
| latest-view | last_seen | 89.05% / 89.05% | 41.02% | 41.02% | 285/285 | Unattainable | Unattainable |
| last-sighting | all | 61.40% / 84.89% | 96.09% | 88.69% | 390/1819 | 64.45% / 86.69% | 62.23% / 84.52% |
| last-sighting | same_object | 59.26% / 82.09% | 100.00% | 97.07% | 13/292 | 61.30% / 84.23% | 59.88% / 81.95% |
| last-sighting | left_right | 62.80% / 90.52% | 93.49% | 82.42% | 374/1242 | 64.21% / 89.91% | 63.10% / 90.56% |
| last-sighting | last_seen | 60.00% / 73.60% | 100.00% | 99.12% | 3/285 | 69.11% / 82.93% | 66.59% / 81.34% |
