# AEGIS Radar System: Dataset Expansion Guide

This guide contains the key terminology and sources for finding free, high-quality radar data to expand your ResNet CNN's capabilities.

## 1. Keywords for Searching
When searching on platforms like Kaggle, Google Dataset Search, or academic repositories, use these exact terms to avoid irrelevant weather/marine radar data:
- **"FMCW Radar Dataset"** (Frequency Modulated Continuous Wave - matches your 24GHz hardware).
- **"Micro-Doppler Signature Dataset"** (The scientific term for the spectrograms you are generating).
- **"Radar Spectrogram Classification"**
- **"mmWave Radar Human Dataset"** (Millimeter-wave radar).

## 2. Best Free Sources
- **IEEE DataPort:** A massive repository for engineering datasets. Search for "FMCW" or "Micro-Doppler". (Requires free account).
- **Zenodo (CERN):** Open-access academic repository. Great for finding raw CSV and MATLAB matrices used in published research.
- **GitHub:** Search for `FMCW dataset` or `micro-Doppler dataset` in repositories to find links to Google Drive or Mega folders hosted by researchers.
- **Kaggle:** Continue monitoring Kaggle using the specific keywords above.

## 3. Recommended New Categories
To improve the AEGIS system's threat detection, consider training the AI on these distinct classes:
- **Birds / Avian:** *Crucial* for differentiating from drones to reduce false positives.
- **Bicycles / Motorcycles:** Distinct from humans and cars.
- **Rain / Clutter:** A dedicated "weather" or "noise" class helps the AI ignore environmental interference.
- **Payload vs. No-Payload Drones:** Some advanced datasets distinguish between drones carrying objects and those that are not.

## 4. Data Formats
Your current pipeline ingests CSV data and converts it into spectrogram heatmaps for the ResNet model. 
- **Ideal formats:** Pre-processed spectrogram images (PNG/JPG) or raw CSV matrices.
- **Avoid if possible:** Raw `.bin` (binary) radar data, as this requires complex Digital Signal Processing (DSP) to convert into spectrograms before you can even use it.
