# SoundFinder

SoundFinder is an intelligent audio sample retrieval tool designed to integrate with a music production workflow using FL Studio.

Given a reference audio track, SoundFinder analyzes and separates its audio components, identifies the corresponding instruments using machine learning, and searches the user's local sample library for acoustically similar sounds.

## Project status

SoundFinder is currently under development as part of a student project.

## V1 Objectives

- Import and analyze a reference audio track
- Separate the track into exploitable audio components
- Detect onsets in an isolated reference stem
- Extract up to a 0.3-second window after each refined onset, leaving a short guard before the next onset
- Mark windows shorter than 0.08 seconds as ambiguous instead of classifying them
- Use pure hi-hat hits as a template bank to match and remove hi-hat variants from kick/snare hits
- Number distinct hi-hat variants and export a catalog that records which variant was subtracted from each one-shot
- Classify kick, snare, and closed hi-hat hits using acoustic rules (initial prototype)
- Index a local sample library
- Search for acoustically similar samples
- Return and preview the most relevant samples
- Integrate with the FL Studio workflow

## Team

Student project developed by a team of 5.