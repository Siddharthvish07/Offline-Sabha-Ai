# Changelog

All notable changes to **Sabha AI** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`MAJOR.MINOR.PATCH`).

## [Unreleased]

## [2.6.0] - 2026-12-15

> **Versioning Baseline Note:** Prior to adopting formal Semantic Versioning, the codebase tracked internal platform markers at `2.4.0-GOV` (validation baseline) and `2.5.0-GOV` (`app/config.py`). This release establishes `VERSION` as the single source of truth at `2.6.0` to reflect the backward-compatible features, AI improvements, and recording fixes built on top of the `2.5.0-GOV` codebase without fabricating historical releases.

### New Features
- **Manual MoM Editing:** Added manual editing functionality for AI-generated Minutes of Meeting (MoM), allowing operators to revise, save, and approve generated MoM markdown content.

### Improvements
- **AI-Generated Meeting Minutes (MoM):** Improved post-meeting AI MoM generation so generated minutes are more structured, accurate, and meaningful.

### Bug Fixes
- **Meeting Recording Pause & Resume:** Fixed Pause and Resume recording controls so active meeting recordings pause and resume reliably without state or duration tracking issues.

### Breaking Changes
- None.
