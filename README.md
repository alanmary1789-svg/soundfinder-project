# SoundFinder

SoundFinder is an intelligent audio sample retrieval tool designed to integrate with a music production workflow using FL Studio.

Given a reference audio track, SoundFinder analyzes and separates its audio components, identifies the corresponding instruments using machine learning, and searches the user's local sample library for acoustically similar sounds.

## Sample audio input specification

The sample loader accepts WAV files and constant-bitrate 320 kb/s MP3 files. Files longer than 4 seconds are rejected. Accepted files are converted to mono, resampled to 44.1 kHz, and represented internally as `float32` samples.

## Project status

SoundFinder is currently under development as part of a student project.

## V1 Objectives

- Import and analyze a reference audio track
- Separate the track into exploitable audio components
- Identify instruments using machine learning
- Index a local sample library
- Search for acoustically similar samples
- Return and preview the most relevant samples
- Integrate with the FL Studio workflow

## Team

Student project developed by a team of 5.