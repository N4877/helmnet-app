---
title: HelmNet Helmet Detection
emoji: ⛑️
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
---

# HelmNet: Safety Helmet Detection

A Streamlit app that checks whether a construction worker in a photo is wearing a safety helmet.

- Model: VGG16 (frozen, ImageNet weights) + dense layers (256, 32, 1 sigmoid)
- Data: 631 images (311 with helmet, 320 without), resized to 200x200

Built by Noha Nway.
