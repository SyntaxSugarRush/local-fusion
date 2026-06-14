# Local Fusion - Implementation Plan

## Overview
Local implementation of OpenRouter's Fusion feature: multi-model deliberation engine.

## Status
- Core pipeline: DONE (fusion.py - panel, judge, synthesis)
- CLI args and presets: DONE
- README: DONE
- Config file: DONE

## Remaining Tasks

### Task 1: Add unit tests for core pipeline
**What:** Create test_fusion.py with unit tests for:
- `LLMClient.chat()` request formatting
- `run_panel()` parallel dispatch and error handling
- `run_judge()` JSON parsing (valid JSON, markdown-fenced JSON, malformed)
- `run_synthesis()` prompt construction
- `FusionResult` dataclass initialization
- Preset configuration validation

**Approach:** Use pytest with httpx mocking. Test error paths (all panels fail, partial failures).

### Task 2: Add --dry-run mode and requirements.txt
**What:**
- `--dry-run` flag: show what would happen (panel models, judge, estimated cost) without calling APIs
- `requirements.txt` with httpx and rich
- Make fusion.py executable (chmod +x)

**Approach:** Simple additions to existing code.

### Task 3: Verify CLI works end-to-end
**What:** Run syntax check, verify --help output, verify --list-presets, verify --dry-run mode.

**Approach:** Run the script and validate output.
