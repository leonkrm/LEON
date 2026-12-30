# ADR-0005: Desktop Application Framework (Fedora 45 GNOME Wayland)

**Date:** 2026-12-30  
**Status:** Accepted (Stage 8)

## Context

LEON needs a native Desktop application for Fedora 45 / GNOME Wayland that communicates strictly with LEON Core over HTTP API (no duplicated AI, memory, conversation, or model routing logic inside the GUI), supports Dark and Light themes with a distinct LEON visual identity, stays lightweight on a 16 GB RAM / 6 GB VRAM laptop running local LLMs, and supports deterministic automated GUI testing.

## Framework Comparison

| Framework | Fedora 45 Wayland | Python 3.13 `.venv` Fit | RAM Overhead | Custom Identity & Animations | Automated Testing | Verdict |
|---|---|---|---|---|---|---|
| **`PySide6-Essentials` (Qt 6)** | Native `wayland` QPA + HiDPI | Prebuilt `manylinux` wheel, zero system `dnf` changes | ~60–90 MB RAM | Full QSS Dark/Light theming, `QPropertyAnimation`, custom widgets | `QT_QPA_PLATFORM=offscreen` in `pytest` | **Selected** |
| GTK4 / Libadwaita (`PyGObject`) | Native GNOME | Not installed in Python 3.13; needs system `dnf` dev packages | ~50 MB | Strong GNOME integration, less portable in `.venv` | Needs virtual display | Rejected |
| Electron / Node.js | Wayland via Chromium flags | Separate JS build pipeline | 400–800 MB RAM | Full HTML/CSS | Heavy browser runner | Rejected |
| Tauri (Rust) | WebKitGTK | `cargo` not installed | ~100 MB | Full HTML/CSS | Complex setup | Rejected |
| Tkinter | XWayland only | Not installed in Python 3.13 | Low | Dated UI | Limited | Rejected |

## Decision

1. Build `apps/desktop/` using **PySide6-Essentials (Qt 6)** targeting native Wayland (`QT_QPA_PLATFORM=wayland` when running on GNOME Wayland, `offscreen` in automated tests).
2. Keep Desktop strictly thin: all AI, session, memory, knowledge, agent, and speech operations flow through a typed `httpx`-based `LeonAPIClient` (`apps/desktop/api_client.py`) backed by LEON Core FastAPI endpoints.
3. Persist only client-side UI preferences (theme, API base URL, window geometry, last active session ID, voice auto-speak toggle) in `DesktopSettingsStore` (`apps/desktop/settings_store.py`).
4. Establish LEON's visual identity ("Obsidian & Amber" dark theme, "Alabaster & Slate" light theme) with a compact icon-rail navigation layout, live model/connection pulse indicator, grounded source cards, and interactive task/approval panels.
