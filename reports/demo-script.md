# Four-minute SentinelVision demo

Before recording, launch the local app, confirm the sidebar device, and choose
three locally available JPEGs for the batch. Keep upload files and derived
screenshots local unless redistribution permission is verified.

| Time | Show | Say |
| --- | --- | --- |
| 0:00–0:30 | Overview and partition chart | “SentinelVision classifies six NEU steel surface defect categories. The supplied validation folder became an untouched 360-image test partition. Training and internal validation were split by group.” |
| 0:30–1:20 | Surface Inspection, local crazing example, Classify surface | “ResNet-18 returns ranked softmax scores. This live duration includes preprocessing and scoring. The saved GPU benchmark times only a forward pass. Image quality compares to training-only reference ranges.” |
| 1:20–2:00 | Explainability, misclassified scratch, target switch and opacity | “The model called this scratch inclusion at 90.82% confidence. The overlay uses target-class gradients. Changing the target illustrates the map’s dependence on the requested class.” |
| 2:00–2:40 | Batch Inspection, three local files, filter and export | “A batch records each prediction and skips invalid files individually. The table can be filtered and exported for review.” |
| 2:40–3:15 | Model Analytics and selected confusion matrix | “ResNet-18 achieved 359 out of 360. The custom CNN achieved 358 and uses a much smaller checkpoint. Model selection happened on internal validation before held-out evaluation.” |
| 3:15–4:00 | Robustness benchmark and one live contrast change | “On held-out images, the strongest contrast reduction lowered macro F1 by about 70 points. This playground runs fresh predictions. The six-class dataset has no verified healthy class, and production reliability needs independent field data.” |

Close on the reproducible workflow and direct viewers to the report and notebook.
