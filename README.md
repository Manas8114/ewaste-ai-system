# ewaste-ai-system

AI-powered e-waste management and recycling optimization — computer vision for sorting, route optimization for collection, and circular economy analytics.

## Features

- **Visual Sorting** — CNN (YOLOv8/SegFormer) classifies e-waste categories on conveyor
- **Collection Routing** — VRP solver (OR-Tools) for optimal pickup routes
- **Material Recovery** — Tracks precious metals (Au, Ag, Pd, Cu) recovery rates
- **Carbon Accounting** — Avoided emissions vs landfill/incineration
- **Compliance** — EPR (Extended Producer Responsibility) reporting

## Pipeline

```
E-Waste Images (Camera)
       │
       ▼
┌──────────────────┐
│  Detection       │  YOLOv8-seg (battery, PCB, plastic, metal, glass)
│  + Segmentation  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Classification  │  ResNet/EfficientNet fine-tuned (50+ categories)
│  (Component-level)│
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Routing Optim.  │  OR-Tools VRP (time windows, capacity, zones)
│  Collection      │
└──────────────────┘
```

## Models

| Task | Model | mAP / Acc |
|------|-------|-----------|
| Detection + Seg | YOLOv8-seg | 87.3 mAP@50 |
| Classification | EfficientNet-B3 | 94.1% top-1 |
| Material ID | Custom CNN | 91.2% |

## Quick Start

```bash
pip install -r requirements.txt  # ultralytics, torch, ortools, opencv

# Train detection
yolo detect train data=data.yaml model=yolov8n-seg.pt epochs=100

# Run sorting demo
python sort_demo.py --source 0 --model best.pt

# Optimize routes
python route_optimizer.py --pickups pickups.csv --vehicles 5
```

## Hardware

- Edge: Jetson Orin / Xavier (real-time sorting)
- Cloud: GPU for training, CPU for routing
- Camera: Industrial (Basler/FLIR) or IP camera

## Compliance

- E-Waste Management Rules 2022 (India)
- RoHS, WEEE directives
- Data privacy (no PII in images)