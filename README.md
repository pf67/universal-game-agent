# Universal Game Agent

A domain-pure (`I2 = 0`), cross-genre autonomous game-playing runtime, multi-driver execution layer, and self-improving VLM data flywheel supporting **2D RPG**, **Card/Board Strategy**, **Long-Horizon Mystery/Courtroom AVG**, **Parser Interactive Fiction**, and **Real-Time Tactical Grid / Tower Defense**.

## Architecture

```text
packages/
  game-agent-core/        # Pure runtime-agnostic kernel (zero Node/Electron imports)
    src/
      campaign/           # CampaignCoordinator, ProgressRatchet, MilestoneTombstone, ProofAuthority
      logistics/          # HomeostaticLogisticsPlanner & generic HUD numeric resource projector
      epistemic/          # 5-gate EpistemicSupervisor, ExternalEvidenceQuarantine & causal sandbox
      kernel/             # 6-stage unified loop, 7-level arbitration, bypass blocking & session lifecycle
      memory/             # L0/L1/L2 memory scopes, BM25 + CJK bigram narrative search, StateGraph
      objectives/         # Autonomous LeadLedger goals, objective tree & causal predicate verification
      diagnostics/        # CanonicalProgress, Meta-Reflection, forced_submission_modal, TempoPacing
      deliberation/       # Tier-1/Tier-2 routing, prompt-composer (frozen v1..v3.1 + v3.2), parser

  game-agent-node/        # Node.js runtime adapters & drivers
    src/
      drivers/            # web-playwright (DOM + pure-Canvas norm1000 + multi-layer canvas digest),
                          # emulator-vbam, desktop-win32 (non-activating, blank-white WGC fallback,
                          # two-phase WAL INI/JSON patching), visual-icon-detector & vision grounder
      epistemic/          # SSRF IP-pinned keyless HTTPS search + optional OpenAI/DeepSeek mentor adapter
      memory/             # PersistentGameMemoryStore with HMAC v2 envelope attestation
      packs/              # Declarative RunPolicy & UI consequence pack loaders
      replay/             # Deterministic offline JSONL trajectory replay & rescoring

scripts/
  generic-web-game-validation.ts       # Universal Web Playwright campaign runner
  generic-pixel-game-validation.ts     # Universal emulator-vbam pixel campaign runner (isolated workDir)
  generic-desktop-game-validation.ts   # Universal desktop-win32 runner (two-phase WAL save isolation)
  fixtures/                            # Generic HTML test fixtures (e.g. tactical-grid-td-arena)

services/
  game-data-flywheel/     # Python data flywheel, M13-4 epistemic detachment & Clear@B evaluator,
                          # V4.7 bundle assembler & Colab training/eval pipelines
```

## Core Architectural Invariants

1. **Strict Domain Purity (`I2 = 0`)**: Zero game-specific walkthroughs, entity names, or single-game patches in the core kernel or drivers.
2. **7-Level Single Arbitration**: `Safety Contract > Terminal Recovery (checkpoint: 'recovery') > Emergency Survival > Locked Resupply > Active Epistemic Hypothesis Verification > Suspended Frontier Bookmark > Standard P0/P1/P2`, with unconditional Short-Circuit / Auto-Skill blocking and mid-macro survival interruption.
3. **Quarantined Autonomous Epistemic Self-Repair**:
   - External search (`epistemic.search`) and optional external mentor (`epistemic.consult`, e.g. OpenAI / DeepSeek compatible endpoints) are strictly gated behind 5 Core authorization gates, DNS-verified SSRF IP-pinning, immediate `anti_bot_gated` skip on CAPTCHA/Turnstile, and `ExternalEvidenceQuarantine`.
   - Raw webpage/mentor prose never enters `scratchpad` or `PersistentGameMemory`; only hypotheses causally verified inside `EpistemicHypothesisSandbox` earn a signed `KnowledgeVerificationProof`.
4. **Physical Save & Desktop Isolation**:
   - Two-phase WAL save backup and byte-exact SHA-256 rollback for desktop games, plus exclusive isolated session work directories for emulator savestates.
   - Non-activating background Win32 input preserving `foregroundStealCount = 0`.
5. **Prompt Distribution Freeze**: Legacy prompt contracts (`v1-sft-compat`, `v2.2`, `v3.0`, `v3.1`) remain byte-frozen for backward replay/model parity; campaign/logistics/epistemic capabilities are cleanly scoped to `v3.2`.

## Quick Start

### TypeScript Core & Node Runtime

```bash
pnpm install
pnpm run build
pnpm run typecheck
pnpm run test:core
pnpm run test:node
```

### Python Data Flywheel Tests

```bash
pnpm run test:flywheel
# or:
cd services/game-data-flywheel && python -m unittest discover -s tests -p "test_*.py"
```

### Enabling an Optional External Mentor (e.g. DeepSeek)

Credentials are read strictly from allowlisted environment variable names (`OPENAI_*`, `GEMINI_*`, `MIMO_*`, `ANTHROPIC_*`, `DEEPSEEK_*`, `AIRI_MENTOR_*`) and are never logged or persisted:

```bash
export DEEPSEEK_API_KEY="your-key"
pnpm exec tsx scripts/generic-web-game-validation.ts \
  --profile <suite.json> \
  --campaign --campaign-budget 100 --checkpoint recovery \
  --epistemic-mode on_impasse \
  --mentor-base-url https://api.deepseek.com/v1 \
  --mentor-model deepseek-chat \
  --mentor-api-key-env DEEPSEEK_API_KEY
```

*(On local workstations running Clash/Mihomo TUN Fake-IP `198.18.0.0/15`, pass `--epistemic-allow-tun-fake-ip` or set `AIRI_EPISTEMIC_ALLOW_TUN_FAKE_IP=1`; full TLS SNI + CA certificate verification remains enforced.)*

## License

MIT — see [LICENSE](./LICENSE).
