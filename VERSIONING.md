# Sabha AI — Versioning & Release Guide

Sabha AI follows **Semantic Versioning 2.0.0** (`MAJOR.MINOR.PATCH`) and maintains a structured release history in [CHANGELOG.md](CHANGELOG.md).

---

## 1. Semantic Versioning Rules

Every version number has the format `MAJOR.MINOR.PATCH` (e.g., `2.6.0`):

- **MAJOR (`X.0.0`)**: Incompatible API, database schema, data format, or breaking architectural changes.
- **MINOR (`2.X.0`)**: New backward-compatible features or significant functionality improvements (resets `PATCH` to `0`).
- **PATCH (`2.6.X`)**: Backward-compatible bug fixes, minor corrections, and stability patches.

---

## 2. Single Source of Truth

The authoritative application version lives in the root [`VERSION`](VERSION) file:

- `VERSION` — Plain-text `MAJOR.MINOR.PATCH` string (e.g., `2.6.0`).
- `app/__init__.py` — Reads `VERSION` into `app.__version__`.
- `app/config.py` — Exposes `APP_VERSION = __version__`.
- `app/main.py` — Uses `APP_VERSION` for the FastAPI application version (`/docs`, `/openapi.json`) and root status payload.

Because `app/__init__.py` and `app/config.py` read from `VERSION` automatically, developers only need to update **`VERSION`** and **`CHANGELOG.md`** when cutting a new release.

---

## 3. Release Workflow for Developers

Follow these steps whenever a new feature, improvement, or bug fix is ready to be released:

1. **Determine the next SemVer number** from the changes since the last release:
   - Breaking change → bump `MAJOR` (e.g., `2.6.0` → `3.0.0`)
   - Backward-compatible feature or improvement → bump `MINOR` (e.g., `2.6.0` → `2.7.0`)
   - Backward-compatible bug fix → bump `PATCH` (e.g., `2.6.0` → `2.6.1`)

2. **Update `VERSION`**:
   - Replace the version string in `VERSION` with the new `MAJOR.MINOR.PATCH` value (no `v` prefix, no trailing spaces).

3. **Update `CHANGELOG.md`**:
   - Move items from `## [Unreleased]` into a new dated section:
     ```markdown
     ## [X.Y.Z] - YYYY-MM-DD

     ### New Features
     - ...

     ### Improvements
     - ...

     ### Bug Fixes
     - ...

     ### Breaking Changes
     - None.
     ```
   - Omit empty optional sections if desired, or explicitly keep `Breaking Changes` noted as `None.` when there are none.

4. **Verify versioning & tests**:
   ```powershell
   python -m unittest tests.test_versioning -v
   ```

5. **Commit and tag in Git** (do not rewrite history or auto-push without review):
   ```powershell
   git add VERSION CHANGELOG.md
   git commit -m "chore(release): vX.Y.Z"
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   ```

6. **Push only when explicitly ready**:
   ```powershell
   git push origin main --follow-tags
   ```
