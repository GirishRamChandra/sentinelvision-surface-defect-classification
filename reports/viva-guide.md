# SentinelVision viva guide

1. **What task does SentinelVision solve?** Six-way image classification for steel surface defect categories in the assigned NEU benchmark.
2. **Which categories are represented?** Crazing, inclusion, patches, pitted surface, rolled-in scale and scratches.
3. **Can the system identify healthy steel?** The dataset has no verified healthy class. The classifier ranks the six known defects.
4. **What is the assigned data source?** Kaustubh Dixit’s Kaggle NEU Surface Defect Database, version 1, based on the NEU benchmark by Kechen Song and Yunhui Yan.
5. **What makes acquisition reproducible?** A version-specific endpoint, a pinned ZIP SHA-256, recorded member SHA-256 digests and deterministic validation.
6. **How many images are used?** There are 1,800 originals, 1,799 active images, and a 1,150 / 289 / 360 train, internal-validation and test split.
7. **How did you prevent duplicate leakage?** Group exact and known related images, exclude the training member of the crossing candidate pair, and check file, pixel and group overlaps.
8. **Does duplicate screening rule out leakage completely?** It detects known and observable similarity. Acquisition-level grouping cannot be checked without coil or run identifiers.
9. **Why preserve the supplied validation folder as test?** It provides a fixed held-out partition while the original training folder supplies both development splits.
10. **What is the fixed class order based on?** A shared six-label mapping reused by manifests, training, evaluation and inference.
11. **What preprocessing do all models use?** Resize to 224 × 224. CNN uses grayscale. Transfer models receive three replicated channels and fixed ImageNet normalization.
12. **What changes between train and evaluation transforms?** Random horizontal and vertical flips run during training only. Evaluation is deterministic.
13. **Describe the custom CNN.** Four convolution–batch normalization–ReLU–pool blocks feed global adaptive pooling, dropout and a six-logit linear head.
14. **Why use transfer learning here?** ImageNet backbones supply reusable visual features for a small labeled dataset.
15. **How do you fine-tune the pretrained models?** Train the new head for two epochs with the backbone frozen, then unfreeze all parameters and lower the learning rate.
16. **What was the optimizer and loss?** AdamW and cross-entropy with FP16 autocast and gradient scaling on CUDA.
17. **What controls training duration?** A maximum of 30 epochs and seven full-training epochs without improvement.
18. **How was the model chosen?** Internal validation macro F1, with fixed epoch and model ordering to resolve ties. The held-out test did not select it.
19. **Why report macro F1?** It weights classes equally and combines class-level precision and recall into one summary.
20. **How did ResNet-18 perform on test?** 359 of 360 correct with 99.72% accuracy, 99.72% macro F1 and 0.999963 macro OvR AUC.
21. **What was the error?** One scratch image was classified as inclusion with 90.82% softmax confidence.
22. **What trade-off does the CNN offer?** 99.44% held-out accuracy with a 0.38 MiB checkpoint and 0.48 ms median GPU forward latency.
23. **How was latency measured?** Synchronized batch-one forward passes on resident 224 × 224 tensors after 25 warm-ups, with 100 trials.
24. **How were confidence intervals estimated?** Two thousand class-stratified bootstrap draws at the original per-class counts from the fixed held-out predictions.
25. **What is the Grad-CAM target layer?** The last convolution in ResNet-18’s final residual block, `layer4[-1].conv2`.
26. **How does Grad-CAM construct the map?** Spatially averaged target-logit gradients weight feature channels, then ReLU and resizing produce a coarse heatmap.
27. **How was the explanation sanity-checked?** Maps changed under alternate targets and after reinitializing the final convolution and head in a separate model.
28. **Why skip temperature scaling?** Internal validation had no classification errors. The available data provide weak evidence about confidence on mistakes.
29. **What do the quality warnings represent?** Measurements outside the 1st–99th percentiles of the training partition. They are descriptive image statistics.
30. **Which perturbation hurt most at its strongest tested setting?** Contrast reduction to 0.25 lowered macro F1 by 69.96 percentage points.
31. **How does batch processing handle invalid input?** Each file is validated independently, valid files are processed in bounded chunks, and skipped files retain an explanatory status.
32. **What makes a public repository safe to prepare?** Keep dataset files, derived imagery, model weights, credentials and notebook outputs out of version control. Provide regeneration commands and attribution.
33. **What is the next capability to validate?** Independent production-line performance including healthy controls, group-aware evaluation and calibration with enough observed errors.
