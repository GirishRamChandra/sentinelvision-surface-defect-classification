# Internship submission checklist

## Local preparation

- [x] Verify dataset attribution, version and Unknown redistribution license.
- [x] Confirm the release archive and file hashes.
- [x] Verify leakage controls, split totals and original model selection.
- [x] Recompute frozen held-out metrics without altering stored results.
- [x] Prepare the output-free, executable workflow notebook.
- [x] Execute the notebook outside the tracked tree and pass the clean-environment test suite.
- [x] Verify CPU and CUDA inference, Grad-CAM, and local dashboard startup.
- [x] Finalize the README, technical report, demo script and viva guide.
- [x] Check that downloaded data, model weights, credentials and derived images are ignored.
- [x] Keep the dashboard bound to loopback by default.

## Handoff

- [ ] Confirm internship-specific submission format and any required declaration.
- [ ] Confirm code licensing, attribution and the intended public Git author identity.
- [ ] Review residual dependency advisories and the checkpoint redistribution decision before any public release.
- [ ] Clear any notebook outputs after demonstrating the workflow.
- [ ] If explicitly requested later, create the remote repository and publish the reviewed commit.
- [ ] If explicitly requested later, generate the final submission PDF from reviewed materials.

Proposed repository name: `sentinelvision-surface-defect-classification`

Proposed description: An explainable deep learning system for industrial steel
surface defect classification using CNNs, transfer learning, Grad-CAM and an
interactive Streamlit dashboard.

Proposed topics: `deep-learning`, `computer-vision`, `pytorch`, `resnet18`,
`efficientnet`, `grad-cam`, `surface-defect-classification`, `streamlit`,
`industrial-ai`, `explainable-ai`.
