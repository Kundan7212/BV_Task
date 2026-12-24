# Frozen evaluation on previously seen dev

| Method | Type | Raw coverage | Operating accuracy | Operating coverage | Correct abstentions | Accuracy at 60% | Accuracy at 80% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | all | 96.41% | 93.74% | 65.55% | 1126/1819 | 94.69% | 90.41% |
| memory | same_object | 100.00% | 96.37% | 75.39% | 141/292 | 99.02% | 95.98% |
| memory | left_right | 94.01% | 97.49% | 56.97% | 868/1242 | 96.85% | 94.06% |
| memory | last_seen | 100.00% | 83.45% | 81.45% | 117/285 | 88.13% | 83.78% |
| greedy | all | 84.88% | 92.63% | 68.34% | 865/1819 | 92.77% | 90.50% |
| greedy | same_object | 100.00% | 97.07% | 73.44% | 154/292 | 99.02% | 96.22% |
| greedy | left_right | 74.80% | 94.38% | 62.57% | 634/1242 | 94.25% | Unattainable |
| greedy | last_seen | 100.00% | 84.48% | 80.57% | 77/285 | 84.88% | 84.39% |
| latest-view | all | 27.97% | 96.79% | 27.97% | 1811/1819 | Unattainable | Unattainable |
| latest-view | same_object | 0.00% | — | 0.00% | 292/292 | Unattainable | Unattainable |
| latest-view | left_right | 32.94% | 100.00% | 32.94% | 1234/1242 | Unattainable | Unattainable |
| latest-view | last_seen | 41.02% | 89.05% | 41.02% | 285/285 | Unattainable | Unattainable |
| last-sighting | all | 96.09% | 84.89% | 88.69% | 390/1819 | 86.69% | 84.52% |
| last-sighting | same_object | 100.00% | 82.09% | 97.07% | 13/292 | 84.23% | 81.95% |
| last-sighting | left_right | 93.49% | 90.52% | 82.42% | 374/1242 | 89.91% | 90.56% |
| last-sighting | last_seen | 100.00% | 73.60% | 99.12% | 3/285 | 82.93% | 81.34% |
