# AV-Perception-Benchmark-CARLA

Benchmarking **YOLOv8**, **DETR**, and **Faster R-CNN** for pedestrian detection in the [CARLA](https://carla.org/) autonomous driving simulator (v0.9.15) across five adverse weather conditions.

> Part of an ML course project at the University POLITEHNICA of Bucharest — Erasmus Mundus EPiCo+ programme.

---

## Overview

Perception reliability under adverse weather is one of the core unsolved challenges in autonomous vehicle development. This project systematically evaluates three state-of-the-art object detection models on the same task: pedestrian detection, across a controlled set of degraded visual conditions in CARLA, providing a reproducible benchmark and per-condition performance breakdown.

---

## Models

| Model | Architecture Type | Notes |
|---|---|---|
| YOLOv8 | Single-stage (anchor-free) | Ultralytics implementation |
| DETR | Transformer-based (end-to-end) | Facebook Research |
| Faster R-CNN | Two-stage (region proposal) | Torchvision implementation |

All models run on **CPU-only PyTorch (2.4.1+cpu)** for reproducibility across hardware without GPU requirements.

---

## Weather Conditions

Five weather scenarios are tested, spanning the full range of visual degradation relevant to AV perception:

1. **Clear Noon** — baseline, full visibility
2. **Heavy Rain** — dynamic rain, wet road reflections
3. **Dense Fog** — severely reduced contrast and range
4. **Night** — low ambient light, headlamp-only illumination
5. **Rainy Night** — combined rain and darkness

---

## Project Structure

```
AV-Perception-Benchmark-CARLA/
│
├── modules/
│   ├── module1_camera/         # Camera sensor setup and frame capture
│   ├── module2_pedestrians/    # Pedestrian spawning and navigation
│   ├── module3_inference/      # Model loading and detection inference
│   └── module4_evaluation/     # Metrics: mAP, precision, recall per condition
│
├── models/                     # Model configs and weights (not tracked)
├── results/                    # Output CSVs, plots, per-condition breakdowns
├── notebooks/                  # Analysis and visualisation notebooks
├── requirements.txt
└── README.md
```

---

## Environment

- **CARLA**: v0.9.15
- **Python**: 3.8
- **PyTorch**: 2.4.1+cpu
- **OS**: Windows 10 / Ubuntu 20.04

Install dependencies:

```bash
pip install -r requirements.txt
```

Make sure CARLA 0.9.15 is running before executing any module:

```bash
./CarlaUE4.sh   # Linux
CarlaUE4.exe    # Windows
```

---

## Metrics

Detection performance is evaluated per weather condition using:

- **mAP@0.5** — mean Average Precision at IoU threshold 0.5
- **Precision / Recall** — per-class breakdown for pedestrians
- **Inference time** — average ms per frame per model

---

## Results

> Results and analysis will be updated as experiments complete.

Preliminary findings and per-condition plots will be available in `/results` and the analysis notebooks.

---

## Planned Extensions

- Baseline comparison against **KITTI** and **BDD100K** datasets
- Explainability analysis (GradCAM / attention maps) on failure cases
- ONNX export for potential edge deployment evaluation

---

## Author

**Michael Olaitan Ibitoye**  
Erasmus Mundus Scholar — EPiCo+ (Electric Vehicle Propulsion and Control)  
University POLITEHNICA of Bucharest  
[LinkedIn](https://linkedin.com/in/michael-ibitoye-ola/) · [GitHub](https://github.com/Michael-ola)

---

## License

MIT License
