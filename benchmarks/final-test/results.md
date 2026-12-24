# Frozen evaluation on test

Strict accuracy counts every answered unanswerable query as wrong. Both metrics divide by answered queries.

| Method | Type | Operating strict / label accuracy | Raw coverage | Operating coverage | Correct abstentions | At 60% strict / label | At 80% strict / label |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | all | 67.19% / 93.12% | 96.66% | 69.44% | 2136/4317 | 72.84% / 94.40% | 62.12% / 91.05% |
| memory | same_object | 63.78% / 96.55% | 100.00% | 72.12% | 307/829 | 68.59% / 97.48% | 60.52% / 95.24% |
| memory | left_right | 68.82% / 96.24% | 94.43% | 64.10% | 1640/2868 | 72.39% / 96.96% | 59.40% / 93.69% |
| memory | last_seen | 66.39% / 82.90% | 100.00% | 82.81% | 189/620 | 80.55% / 88.93% | 67.79% / 83.95% |
| greedy | all | 63.41% / 92.71% | 85.78% | 66.44% | 1913/4317 | 64.63% / 92.68% | 60.53% / 91.28% |
| greedy | same_object | 65.22% / 97.16% | 100.00% | 65.43% | 371/829 | 68.51% / 97.56% | 60.52% / 95.61% |
| greedy | left_right | 61.08% / 93.68% | 76.30% | 62.30% | 1386/2868 | 60.97% / 93.65% | Unattainable |
| greedy | last_seen | 67.40% / 86.79% | 100.00% | 79.83% | 156/620 | 67.62% / 87.88% | 67.42% / 86.76% |
| latest-view | all | 96.42% / 97.06% | 27.55% | 27.55% | 4299/4317 | Unattainable | Unattainable |
| latest-view | same_object | — / — | 0.00% | 0.00% | 829/829 | Unattainable | Unattainable |
| latest-view | left_right | 99.00% / 99.90% | 32.62% | 32.62% | 2850/2868 | Unattainable | Unattainable |
| latest-view | last_seen | 90.09% / 90.09% | 39.89% | 39.89% | 620/620 | Unattainable | Unattainable |
| last-sighting | all | 53.81% / 84.86% | 96.46% | 89.47% | 687/4317 | 57.11% / 86.95% | 54.30% / 84.67% |
| last-sighting | same_object | 49.28% / 82.50% | 100.00% | 98.19% | 12/829 | 48.49% / 83.89% | 47.96% / 82.25% |
| last-sighting | left_right | 54.61% / 90.08% | 94.11% | 83.33% | 668/2868 | 56.41% / 89.91% | 55.09% / 90.44% |
| last-sighting | last_seen | 56.28% / 74.05% | 100.00% | 99.17% | 7/620 | 62.65% / 82.75% | 62.54% / 81.76% |
