# AI Assistance Audit Log

| AI Tool | File / Function | Defect | Failing Input | Test Added | Root-Cause Fix | Commit SHA |
|---|---|---|---|---|---|---|
| Antigravity | `src/monitors/acoustic.py:57-64` (`AcousticQualityMonitor.on_event`) | Conflated absent/transcript-only acoustic metadata (`asr_confidence=None`, `diarization_confidence=None`) with measured degraded audio (`low_or_missing_*` / `ACOUSTIC_QUALITY_DEGRADED`), violating `docs/POLICY_SPEC.md` §4.1.9 (`NOT_ACOUSTICALLY_VERIFIED` requirement). | `MonitorEvent(event_type="TURN", payload={"text": "Transcript-only turn without telephony signals."})` | `tests/unit/test_monitors_core.py::test_acoustic_quality_monitor_six_scenarios` | Separated `_absent_spans` (`NOT_ACOUSTICALLY_VERIFIED`) from `_degraded_spans` (`ACOUSTIC_QUALITY_DEGRADED`) in `AcousticQualityMonitor`. | C06-hardening (pre-commit) |
