# Assignment and sensor-noise analysis on previously seen dev

## clean

Strict accuracy counts every answered unanswerable query as wrong. Both metrics divide by answered queries.

| Method | Type | Operating strict / label accuracy | Raw coverage | Operating coverage | Correct abstentions | At 60% strict / label | At 80% strict / label |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | all | 77.12% / 93.74% | 96.41% | 65.55% | 1126/1819 | 80.79% / 94.69% | 68.51% / 90.41% |
| memory | same_object | 79.66% / 96.37% | 100.00% | 75.39% | 141/292 | 89.76% / 99.02% | 75.73% / 95.98% |
| memory | left_right | 78.63% / 97.49% | 94.01% | 56.97% | 868/1242 | 76.57% / 96.85% | 65.91% / 94.06% |
| memory | last_seen | 71.58% / 83.45% | 100.00% | 81.45% | 117/285 | 84.55% / 88.13% | 72.32% / 83.78% |
| one-assignment | all | 68.43% / 89.66% | 84.84% | 79.92% | 668/1819 | 65.66% / 88.05% | 68.43% / 89.65% |
| one-assignment | same_object | 79.79% / 96.37% | 100.00% | 75.39% | 142/292 | 89.76% / 99.02% | 75.85% / 95.98% |
| one-assignment | left_right | 67.94% / 94.43% | 74.74% | 74.74% | 526/1242 | 67.73% / 94.31% | Unattainable |
| one-assignment | last_seen | 60.94% / 73.93% | 100.00% | 100.00% | 0/285 | 60.65% / 72.20% | 61.10% / 73.54% |
| frozen-greedy | all | 70.99% / 92.63% | 84.88% | 68.34% | 865/1819 | 72.36% / 92.77% | 66.97% / 90.50% |
| frozen-greedy | same_object | 80.98% / 97.07% | 100.00% | 73.44% | 154/292 | 90.24% / 99.02% | 75.73% / 96.22% |
| frozen-greedy | left_right | 67.64% / 94.38% | 74.80% | 62.57% | 634/1242 | 68.00% / 94.25% | Unattainable |
| frozen-greedy | last_seen | 69.70% / 84.48% | 100.00% | 80.57% | 77/285 | 70.73% / 84.88% | 69.63% / 84.39% |

## depth-1cm

Strict accuracy counts every answered unanswerable query as wrong. Both metrics divide by answered queries.

| Method | Type | Operating strict / label accuracy | Raw coverage | Operating coverage | Correct abstentions | At 60% strict / label | At 80% strict / label |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | all | 76.81% / 93.35% | 96.29% | 66.11% | 1116/1819 | 81.18% / 94.79% | 68.24% / 90.48% |
| memory | same_object | 79.23% / 95.61% | 100.00% | 75.68% | 143/292 | 89.92% / 99.19% | 75.37% / 95.24% |
| memory | left_right | 78.14% / 96.97% | 93.82% | 58.07% | 852/1242 | 76.79% / 96.53% | 66.23% / 93.98% |
| memory | last_seen | 71.67% / 83.41% | 100.00% | 80.66% | 121/285 | 83.74% / 87.97% | 71.95% / 83.78% |
| one-assignment | all | 68.14% / 89.47% | 84.92% | 80.12% | 665/1819 | 65.36% / 87.96% | 68.12% / 89.48% |
| one-assignment | same_object | 79.05% / 95.50% | 100.00% | 75.98% | 141/292 | 89.92% / 99.19% | 75.49% / 95.12% |
| one-assignment | left_right | 67.74% / 94.17% | 74.87% | 74.87% | 524/1242 | 67.41% / 93.98% | Unattainable |
| one-assignment | last_seen | 60.74% / 74.32% | 100.00% | 100.00% | 0/285 | 60.65% / 73.17% | 60.85% / 73.90% |
| frozen-greedy | all | 70.73% / 92.63% | 85.16% | 68.40% | 859/1819 | 72.01% / 92.87% | 66.77% / 90.62% |
| frozen-greedy | same_object | 80.32% / 96.28% | 100.00% | 73.44% | 153/292 | 89.76% / 99.19% | 75.00% / 95.37% |
| frozen-greedy | left_right | 67.53% / 94.50% | 75.26% | 62.76% | 630/1242 | 67.84% / 94.47% | Unattainable |
| frozen-greedy | last_seen | 69.46% / 84.91% | 100.00% | 80.27% | 76/285 | 69.92% / 85.20% | 69.39% / 84.88% |

## depth-3cm

Strict accuracy counts every answered unanswerable query as wrong. Both metrics divide by answered queries.

| Method | Type | Operating strict / label accuracy | Raw coverage | Operating coverage | Correct abstentions | At 60% strict / label | At 80% strict / label |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | all | 83.22% / 94.33% | 96.64% | 55.16% | 1418/1819 | 79.46% / 93.62% | 67.48% / 88.13% |
| memory | same_object | 85.58% / 97.89% | 100.00% | 60.25% | 209/292 | 85.69% / 97.89% | 71.59% / 93.90% |
| memory | left_right | 86.20% / 98.63% | 94.40% | 47.66% | 1040/1242 | 76.68% / 96.85% | 65.66% / 93.57% |
| memory | last_seen | 75.37% / 82.91% | 100.00% | 72.56% | 169/285 | 83.58% / 87.97% | 70.85% / 79.39% |
| one-assignment | all | 70.29% / 89.11% | 81.09% | 73.16% | 844/1819 | 67.35% / 87.43% | 66.97% / 87.65% |
| one-assignment | same_object | 85.44% / 97.73% | 100.00% | 60.35% | 208/292 | 85.69% / 97.72% | 71.59% / 94.02% |
| one-assignment | left_right | 70.82% / 95.15% | 68.49% | 68.49% | 636/1242 | 70.88% / 95.07% | Unattainable |
| one-assignment | last_seen | 60.06% / 71.48% | 100.00% | 100.00% | 0/285 | 59.84% / 70.57% | 59.88% / 70.98% |
| frozen-greedy | all | 73.14% / 92.14% | 79.69% | 60.14% | 1048/1819 | 73.21% / 92.15% | Unattainable |
| frozen-greedy | same_object | 86.82% / 98.19% | 100.00% | 59.28% | 217/292 | 85.85% / 98.05% | 71.34% / 93.90% |
| frozen-greedy | left_right | 70.65% / 95.41% | 66.15% | 53.91% | 760/1242 | 70.07% / 95.44% | Unattainable |
| frozen-greedy | last_seen | 68.01% / 81.00% | 100.00% | 79.69% | 71/285 | 67.80% / 80.81% | 67.80% / 80.73% |

## pose-1cm-1deg

Strict accuracy counts every answered unanswerable query as wrong. Both metrics divide by answered queries.

| Method | Type | Operating strict / label accuracy | Raw coverage | Operating coverage | Correct abstentions | At 60% strict / label | At 80% strict / label |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | all | 79.91% / 91.96% | 93.79% | 50.55% | 1426/1819 | 74.02% / 89.23% | 63.70% / 83.98% |
| memory | same_object | 70.29% / 87.34% | 100.00% | 60.16% | 162/292 | 70.41% / 87.48% | 63.17% / 83.78% |
| memory | left_right | 87.77% / 99.07% | 89.65% | 42.06% | 1084/1242 | 74.40% / 95.55% | 64.12% / 91.29% |
| memory | last_seen | 73.68% / 82.65% | 100.00% | 66.41% | 180/285 | 77.24% / 84.39% | 65.37% / 77.32% |
| one-assignment | all | 67.58% / 85.12% | 77.11% | 69.16% | 916/1819 | 67.61% / 85.16% | Unattainable |
| one-assignment | same_object | 70.34% / 87.36% | 100.00% | 60.25% | 162/292 | 70.57% / 87.48% | 63.29% / 84.02% |
| one-assignment | left_right | 73.16% / 93.79% | 61.85% | 61.85% | 754/1242 | 72.89% / 93.66% | Unattainable |
| one-assignment | last_seen | 55.57% / 67.68% | 100.00% | 100.00% | 0/285 | 55.77% / 67.15% | 55.37% / 66.95% |
| frozen-greedy | all | 69.23% / 87.30% | 77.30% | 58.59% | 1047/1819 | 69.08% / 87.01% | Unattainable |
| frozen-greedy | same_object | 71.17% / 88.33% | 100.00% | 58.59% | 167/292 | 70.57% / 87.64% | 63.29% / 84.39% |
| frozen-greedy | left_right | 72.62% / 93.57% | 62.17% | 50.65% | 828/1242 | 72.56% / 93.93% | Unattainable |
| frozen-greedy | last_seen | 61.61% / 75.00% | 100.00% | 82.42% | 52/285 | 61.95% / 74.80% | 61.59% / 75.12% |

## pose-3cm-3deg

Strict accuracy counts every answered unanswerable query as wrong. Both metrics divide by answered queries.

| Method | Type | Operating strict / label accuracy | Raw coverage | Operating coverage | Correct abstentions | At 60% strict / label | At 80% strict / label |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | all | 76.60% / 85.54% | 87.66% | 46.33% | 1499/1819 | 66.73% / 79.85% | 59.28% / 77.34% |
| memory | same_object | 60.40% / 79.37% | 99.90% | 59.18% | 149/292 | 59.51% / 78.37% | 54.39% / 73.78% |
| memory | left_right | 94.10% / 99.08% | 79.56% | 35.29% | 1180/1242 | 72.67% / 93.87% | Unattainable |
| memory | last_seen | 63.20% / 69.50% | 99.71% | 66.60% | 170/285 | 66.83% / 72.36% | 56.46% / 64.02% |
| one-assignment | all | 65.15% / 79.61% | 69.84% | 61.70% | 1072/1819 | 65.69% / 79.92% | Unattainable |
| one-assignment | same_object | 60.40% / 79.37% | 99.90% | 59.18% | 149/292 | 59.51% / 78.37% | 54.76% / 74.63% |
| one-assignment | left_right | 77.94% / 94.91% | 49.87% | 49.87% | 922/1242 | Unattainable | Unattainable |
| one-assignment | last_seen | 48.78% / 56.81% | 99.71% | 99.71% | 1/285 | 48.13% / 55.28% | 49.15% / 56.83% |
| frozen-greedy | all | 66.27% / 81.08% | 70.00% | 52.75% | 1189/1819 | 64.75% / 80.24% | Unattainable |
| frozen-greedy | same_object | 61.37% / 80.27% | 99.90% | 58.40% | 153/292 | 59.67% / 79.67% | 54.15% / 74.51% |
| frozen-greedy | left_right | 77.40% / 94.23% | 50.13% | 40.62% | 980/1242 | Unattainable | Unattainable |
| frozen-greedy | last_seen | 53.45% / 62.46% | 99.71% | 83.50% | 56/285 | 52.68% / 61.63% | 52.93% / 61.95% |
