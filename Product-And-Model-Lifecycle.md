The support, maintenance, and end-of-life (EOL) policy for self-managed (SM) / air-gapped Jina AI models. This page defines the lifecycle stages a model moves through, how long each generation is maintained, what "end of life" means when the customer physically holds the weights, and the notice customers receive. It is the reference for field, support, procurement, and audit questions about how long a deployed Jina SM model is supported.

> **Why this page exists.** Hosted-API providers (OpenAI, Cohere, Azure Foundry, Amazon Bedrock) tie "end of life" to a *shutdown date* after which inference returns an error, because they control the endpoint. Air-gapped Jina SM is different: the customer holds the weights inside their own perimeter, so a deployed model **never stops working**, regardless of any upstream change. EOL here governs the **support and maintenance term**, not access. This distinction is the whole point of the air-gap product and is what auditors and procurement need stated explicitly.

## How SM lifecycle differs from hosted APIs

```mermaid
flowchart LR
    classDef hosted fill:#ffe6e6,stroke:#c0392b
    classDef sm fill:#d9f5e0,stroke:#1f8f3a

    subgraph H[Hosted API - vendor controls endpoint]
      H1[GA] --> H2[Legacy] --> H3[Deprecated] --> H4[Shutdown
410 Gone - inference STOPS]:::hosted
    end

    subgraph S[Jina SM air-gap - customer holds weights]
      S1[GA] --> S2[Legacy] --> S3[Maintenance End] --> S4[End of Life
support ends - inference KEEPS RUNNING]:::sm
    end
```

| Dimension | Hosted API (OpenAI / Cohere / Azure) | Jina SM (air-gap) |
|---|---|---|
| What EOL revokes | Access to the model (endpoint shut down) | Support and maintenance only |
| Does inference stop at EOL? | Yes - requests fail (`410 Gone` / error) | **No** - the bundle runs indefinitely offline |
| Who holds the weights | Vendor | **Customer**, baked into the bundle |
| Forced migration | Yes | **Never** - customer chooses when to upgrade |
| Trigger for migration | Shutdown date | Customer's own risk/quality/compliance decision |

## Lifecycle stages

Every Jina SM model generation is in exactly one stage. Stages track the level of **support and maintenance** Jina/Elastic commits to, not whether the model runs.

| Stage | What it means | New deployments | Existing deployments run? | Maintenance (CVE / bug fixes) | Support (Q&A, guidance) |
|---|---|---|---|---|---|
| **GA (General Availability)** | Current recommended generation for its capability (text embedding, reranker, reader, multimodal). | Recommended | Yes | Yes | Full |
| **Legacy** | A newer generation exists and is recommended. The model is still fully supported; plan migration at your convenience. | Allowed | Yes | Yes | Full |
| **Maintenance** | Superseded by at least one newer generation. Receives security/critical-bug maintenance to the runtime (server, dependencies) but no functional enhancement. Migration recommended. | Discouraged | Yes | Security/critical only | Full |
| **End of Life (EOL)** | No further maintenance or support from Jina/Elastic. The model **continues to run** in the customer's environment; the customer owns ongoing operation. | Not recommended | Yes (customer-operated) | None from Jina/Elastic | Best-effort / none |

There is **no "Shutdown"/"Retired" stage** for SM, because there is no vendor-controlled endpoint to shut down. This is the core guarantee of the air-gap product: *once bundled, a model keeps working forever* (see [Versioning & Updates -> What a bundle pins](Versioning-And-Updates), [FAQ -> What if the model upstream gets pulled from HuggingFace?](FAQ)).

## Maintenance term

The **Maintenance Term** is the window during which Jina/Elastic provides maintenance (runtime security patches, critical bug fixes, dependency updates) for a model generation.

For each Jina SM model generation, the Maintenance Term runs for the longer of:

- **18 months** from the model generation's GA (initial public release) date, **or**
- **12 months** from the GA date of its **direct replacement** generation.

Whichever is later. This mirrors the intent of Elastic's own maintenance policy (maintenance for the longest of a fixed window after GA or a fixed window after the successor ships) and provides a guaranteed overlap so customers always have at least a year to migrate after a replacement lands. After the Maintenance Term ends, the generation enters **End of Life**: it keeps running in the customer's environment, but Jina/Elastic no longer issues fixes for it.

```mermaid
timeline
    title Example: a text-embedding generation
    GA (T0) : Recommended, full support
    T0 + 18mo OR replacement GA + 12mo (later) : Maintenance Term ends
    After term : End of Life - runs forever, no further Jina fixes
```

### Worked example

- `jina-embeddings-v3` GA: **2024-09-18**
- `jina-embeddings-v5-text-*` (direct replacement) GA: **2026-02-18**
- Maintenance Term end = later of:
  - 2024-09-18 + 18 months = 2026-03-18
  - 2026-02-18 + 12 months = 2027-02-18  ← later
- So `jina-embeddings-v3` is maintained until at least **2027-02-18**, giving v3 deployments a full 12 months of overlap with v5 to plan and validate a migration.

## Support term

Support (customer questions, deployment/integration/sizing/migration guidance) tracks the parent Elastic support entitlement and applies while the model is in GA, Legacy, or Maintenance stage. Formal support tiers, SLAs, and schedules are defined in the Jina SM Support Policy (in progress; see [FAQ](FAQ) and the SM Support policy work owned by Elastic Support). For air-gapped/regulated deployments, support is delivered through the customer's approved channel and does not require the model to phone home.

## Notice and communication

Because nothing is force-retired, notice is advisory (to help planning), not a countdown to loss of access.

| Event | Notice | Channel |
|---|---|---|
| New GA generation released (predecessor becomes Legacy) | At release | [Model Catalog](Model-Catalog), release notes, `models/catalog.json` |
| Generation enters **Maintenance** | At least **6 months** before Maintenance Term ends | Release notes, this page, account/support contact |
| Generation reaches **End of Life** | Announced when Maintenance Term ends | This page, release notes |
| Security-critical issue requiring action | As soon as reasonably possible | Support contact, security advisory |

Minimum notice periods align with hosted-provider norms (OpenAI: 6 months for GA models; Azure Foundry: 60 days pre-retirement plus an 18-month GA lifecycle), adapted to the SM model where the deadline is *end of maintenance*, not end of access.

## Determinism and migration guarantees

- **A bundle is immutable.** Same bundle + same input = bit-identical output, forever. Reaching EOL does not change this. See [Versioning & Updates -> Embedding determinism](Versioning-And-Updates).
- **Upgrades are customer-initiated**, using the blue/green pattern in [Versioning & Updates](Versioning-And-Updates). No auto-upgrade, no forced cutover.
- **Reindex planning**: moving between generations changes embeddings; plan a reindex window (see [Versioning & Updates -> Reindex strategy](Versioning-And-Updates)).
- **Long-term continuity**: the Apache-2.0 toolkit, Dockerfiles, and CLI are public. A customer can re-bundle any model they are licensed for from its weights even after EOL, subject to the model license (see [FAQ -> What's the long-term commitment?](FAQ)).

## Licensing at EOL

EOL is independent of license. Model weights remain under their original license (most current generations are CC-BY-NC-4.0; v1/v2 are Apache-2.0 - see [Model Catalog](Model-Catalog)). A CC-BY-NC-4.0 model in production still requires a valid Elastic commercial license regardless of lifecycle stage. EOL does not grant additional license rights, and it does not revoke an existing entitlement to keep running a licensed bundle.

## Current lifecycle status

Generation-level status. Individual model IDs and per-model licenses are in the [Model Catalog](Model-Catalog).

| Capability | GA (recommended) | Legacy / Maintenance | Notes |
|---|---|---|---|
| Text embedding | `jina-embeddings-v5-text-small` / `-nano` (GA 2026-02-18) | `jina-embeddings-v3` (Maintenance, term to >= 2027-02-18) | v2 base models (Apache-2.0) remain available for license-free evaluation |
| Multimodal embedding | `jina-embeddings-v5-omni-small` / `-nano` (GA 2026-05-07) | `jina-embeddings-v4` (Legacy; Qwen Research License), `jina-clip-v2` | omni supersedes v4 multimodal |
| Code embedding | `jina-code-embeddings-1.5b` / `0.5b` (GA 2025-09-01) | - | |
| Reranker | `jina-reranker-v3` (GA 2025-10-01) | `jina-reranker-m0` (multimodal), `jina-reranker-v2-base-multilingual` | |
| Reader / HTML-to-MD | `ReaderLM-v2` (GA 2025-01-16) | `reader-lm-1.5b` / `-0.5b` | |
| Vision-language (reader/OCR) | `jina-vlm` (GA 2025-12-04) | - | |

> Dates are model GA (initial public release) dates from the official model catalog. This table is generation-level guidance; it is not a commitment to retire any model on a specific date, because SM models are not retired.

## Next

- [Versioning & Updates](Versioning-And-Updates) - how to roll out a new generation with zero downtime
- [Model Catalog](Model-Catalog) - per-model params, context, license
- [FAQ](FAQ) - business/licensing and long-term-commitment questions
- [Why Air-Gap](Why-Airgap) - why deployed models never stop working
