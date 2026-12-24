# Dev assignment ablation and sensor-noise protocol

Use the 16 previously seen v3 dev layouts from the final dev evaluation.
Keep the queries, labels, scorer, model and operating thresholds frozen.
Use the same 5,120 queries per configuration.

The assignment ablation runs the memory method with its original width of
12 and a width of 1. Both use the same assignment search, gates, costs and
confidence calculation. Keeping one assignment changes the evidence available
to that calculation. Also run the separately configured frozen greedy method
at every level as a reference.

| Level | Depth SD (m) | Translation SD per axis (m) | Rotation-vector SD per axis (degrees) |
| --- | ---: | ---: | ---: |
| Clean | 0 | 0 | 0 |
| Depth mild | 0.01 | 0 | 0 |
| Depth strong | 0.03 | 0 | 0 |
| Pose mild | 0 | 0.01 | 1 |
| Pose strong | 0 | 0.03 | 3 |

Depth and pose are perturbed separately. The levels are fixed analysis
conditions. Depth noise is zero-mean independent Gaussian noise on valid
pixels, clipped at 1 micrometre. Zero and NaN retain their invalid meaning.
Pose noise is zero-mean Gaussian translation and rotation-vector noise in room
axes, independent across frames. Apply the rotation about the camera centre
with the SO(3) exponential map and add the translation to the camera centre.
Use a seed of 48263 and derive a separate RNG stream from each frame ID and
sensor. Both severities use the same standardized draws. Each method sees the
same perturbed inputs. RGB, boxes, intrinsics and times are unchanged.

Score saved raw answers with the frozen scorer, using unchanged truth and
answerability labels. Report strict accuracy first, label accuracy, coverage
and correct abstentions overall and by type at the frozen operating threshold.
Also report accuracy at matched 60% and 80% coverage where attainable. Clean
memory and frozen greedy raw predictions must match the archived dev outputs.
Citations use the raw prediction path, as in the archived raw output.

From the repo root with the locked container and the existing dev volume:

```powershell
docker run --rm --network none --mount 'type=bind,source=E:\BV_Task,target=/work' --mount 'type=volume,source=spatialmem-benchmark-v3-dev,target=/benchmark,readonly' --workdir /work -e PYTHONPATH=/work/src spatialmem-v2 python scripts/eval_dev_ablation.py --dataset /benchmark/dev --output results/dev-ablation
```
