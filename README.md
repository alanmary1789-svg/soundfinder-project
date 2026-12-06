# SoundFinder

SoundFinder is an intelligent audio sample retrieval tool designed to integrate with a music production workflow using FL Studio.

Given a reference audio track, SoundFinder analyzes and separates its audio components, identifies the corresponding instruments using machine learning, and searches the user's local sample library for acoustically similar sounds.

## Project status

SoundFinder is currently under development as part of a student project.

## V1 Objectives

- Import and analyze a reference audio track
- Separate the track into exploitable audio components
- Detect onsets in an isolated reference stem
- Keep 5 ms before each refined onset and extract up to 0.3 seconds after it, leaving a short guard before the next onset
- Mark windows shorter than 0.08 seconds as ambiguous instead of classifying them
- Use pure hi-hat hits as a template bank to match and remove hi-hat variants from kick/snare hits
- Group similar kick, snare, and hi-hat hits into numbered types, independent of volume
- Export a catalog that records each hit's type and any hi-hat variant subtracted from it
- Export one normalized, listenable representative one-shot per type with a human-readable sound summary
- Reassemble classified one-shots into full-length, time-aligned, type-specific stems, including matched hi-hat components extracted from kick/snare hits
- Classify kick, snare, and closed hi-hat hits using acoustic rules (initial prototype)
- Index a local sample library
- Search for acoustically similar samples
- Return and preview the most relevant samples
- Integrate with the FL Studio workflow

## Team

Student project developed by a team of 5.