# SignalSight – Usability Evaluation (29 Nov 2026)

All 6 core tasks completed on both phone and laptop layouts, with zero accessibility violations and Lighthouse scores of 100 for accessibility, performance and best practices. One issue was found and fixed: text links on the phone were too small to tap.

## Method
- **Automated task walkthrough:** a headless Chrome browser (Playwright) ran 6 user tasks end to end against the app with the trained models, at a phone size (390 × 844, touch) and a laptop size (1440 × 900).
- **Accessibility:** axe-core (WCAG 2.1 A/AA rules) on every screen: login, scan, result, error and history.
- **Page quality:** Google Lighthouse, mobile and desktop presets.
- **Tap targets:** every visible button and link measured against the 44 × 44 px minimum for touch.
- **Expert review:** the app checked against Nielsen's 10 usability heuristics.

## Task results
| Task | Phone | Laptop | User actions | What the app showed |
|---|---|---|---|---|
| T1 Create account and log in | Pass | Pass | 4 | Scan screen |
| T2 Scan a signal photo | Pass | Pass | 2 | GREEN, "Bottom lamp lit", lamp diagram lit; result read aloud automatically |
| T3 Judge how sure the app is | Pass | Pass | 0 | "Unclear" badge and "Confidence 66%" visible without scrolling |
| T4 Scan a 5 s clip | Pass | Pass | 2 | GREEN, 5 of 5 frames, agreement 100% |
| T5 Scan a picture with no signal | Pass | Pass | 2 | "No traffic signal found. Move closer, hold the phone steady and keep the signal in frame." |
| T6 Open history and delete an item | Pass | Pass | 3 | Item removed (2 → 1) |

The in-page camera opened and captured on both layouts; no JavaScript errors occurred. Response times on the live server are in the latency results (photo median 3.1 s, 5 s clip median 15.0 s).

## Accessibility and page quality
| Check | Phone | Laptop |
|---|---|---|
| axe-core WCAG 2.1 A/AA violations (5 screens) | 0 | 0 |
| Lighthouse accessibility | 100 | 100 |
| Lighthouse performance | 100 | 100 |
| Lighthouse best practices | 100 | 100 |
| First / largest content shown | 1.2 s | 0.3 s |
| Layout shift / blocking time | 0 / 0 ms | 0 / 0 ms |
| Tap targets under 44 px | 3 text links, then 0 after the fix | not applicable (mouse) |

Accessibility features in place: colour is never the only cue (lamp position and the colour word are shown too), results are read aloud, every error has a plain-language next step, and the app works with a keyboard and screen reader (skip link, labels, live regions).

## Heuristic review and issues
| Nielsen heuristic | How SignalSight meets it |
|---|---|
| Visibility of system status | Spinner with "Analysing…", result read aloud, confidence bar |
| Match with the real world | Colour word plus lamp position (top, middle, bottom) |
| User control and freedom | Close the camera, switch cameras, delete any history item |
| Consistency and standards | Same result layout for photo and clip; one error style everywhere |
| Error prevention | File type, size and clip length checked before upload |
| Recognition rather than recall | Icons with labels; tips shown before the first scan |
| Flexibility and efficiency | In-page camera, file upload, or the phone's camera app |
| Aesthetic and minimal design | One main action per screen, high-contrast dark theme |
| Help users recover from errors | Every error says what to do next |
| Help and documentation | About page: how it works, how to read results, privacy, tips |

| Issue found | Severity | Status |
|---|---|---|
| Text links ("upload a photo", "upload a clip") only 17 px tall on phones | Minor | Fixed: now 44 px or more |
| Accounts are lost when the free server sleeps (after 15 min idle) | Major | Open: needs a persistent database |
| Close-up LED signals give about 66–70% confidence, shown as "Unclear" | Minor | Open: needs more close-up training data |
| No cancel button while a clip is processed (about 15 s on the live server) | Minor | Open |
