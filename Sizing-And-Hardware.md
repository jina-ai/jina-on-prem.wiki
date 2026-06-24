Capacity planning for jina-airgap deployments. Covers GPU vs CPU choice, VRAM by model, expected throughput, disk, and redundancy.

## The three knobs

```mermaid
flowchart LR
    A[Pick a model] --> B[Pick a runtime]
    B --> C[Size the host]
    C --> D[Estimate throughput]
    D -.- E[If under, add replicas
or move to bigger GPU]
```

## Runtime: GPU or CPU?

| | CPU image (`:cpu` tag) | GPU image (`:gpu` tag) |
|---|---|---|
| Base | `python:3.11-slim` | `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel` |
| Image size | 2-4 GB | 8-12 GB |
| Needs GPU on host | no | yes (CUDA 12.1+, driver 525+) |
| Latency, single request | 200-2000 ms | 10-200 ms |
| Throughput, batched | ~5-20 docs/s (up to ~2x on bf16 CPUs, see below) | 100-1000 docs/s |
| Cost on GCP (1 month, on-demand) | ~$50 (e2-standard-4) | ~$500 (g2-standard-4 + L4) |

**Rule of thumb**: < 10 QPS sustained -> CPU is fine and a lot cheaper. > 10 QPS or latency-sensitive interactive use -> GPU.

> **Maximum GPU throughput under concurrency**: the `:gpu-opt` image tags add server-side dynamic batching — **5-9x** on concurrent small requests, no client-side batching needed. See [GPU dynamic batching](#gpu-dynamic-batching--the-gpu-opt-images).

> **CPU bf16 speedup**: on CPUs with native bf16 matmul (Intel AMX on Sapphire Rapids+, or AVX512_BF16 on Cooper Lake / AMD Zen4) the server auto-enables bf16 autocast, giving roughly **1.8-2.5x** throughput on the embedding families (v5, v4, v2, code, clip-v1) with no measurable accuracy change. It is enabled by a startup probe per model, so models that don't benefit (rerankers, generative, xlm-roberta-flash) transparently stay on fp32. On older CPUs without those instructions it stays on fp32 (emulated bf16 would be slower). When choosing a cloud CPU, prefer a Sapphire Rapids generation (GCP `c3`, AWS `c7i`) to get this for free. See [Runtime tuning](#runtime-tuning).

## Per-model VRAM and recommended GPU

| Model | Min VRAM | Recommended GPU | Notes |
|---|---|---|---|
| jina-embeddings-v5-text-nano | 2 GB | T4 / L4 | CPU also fine |
| jina-embeddings-v5-text-small | 3 GB | L4 / A10G | T4 OK with smaller batches |
| jina-embeddings-v5-omni-small | 8 GB | L4 / A10G / A100 | multimodal |
| jina-embeddings-v4 | 10 GB | A10G / A100 | multimodal, 32K |
| jina-reranker-v3 | 3 GB | L4 | 131K context |
| jina-clip-v2 | 4 GB | L4 | text + image |
| jina-code-embeddings-1.5b | 4 GB | L4 | |
| ReaderLM-v2 | 4 GB | L4 | 512K context, plan for bigger batches |

Full per-model VRAM in the [Model Catalog](Model-Catalog).

> **L4 is the workhorse**. 24GB, sane price, available in most regions, handles any model except v4-multimodal. Default to it unless the customer needs A100 latency or has L4 stockout (see [Troubleshooting -> L4 stockout](Troubleshooting#l4-stockout)).

## Disk planning

```mermaid
flowchart LR
    A[Connected builder
30-200 GB] --> B[.tar.gz
2-12 GB per model]
    B --> C[Air-gapped host
20-100 GB depending on
how many models]
```

- **Builder machine**: 100 GB minimum if bundling 1-2 models. 200 GB+ if bundling all 6 priority models. Each build holds: built image (2-12 GB) + tar.gz (1-7 GB) + Docker BuildKit cache (up to 20 GB).
- **Air-gapped host**: needs ~2x the image size at runtime (image + Docker layer cache). For a 4 GB image, plan 10 GB disk.
- **Reclaim**: `docker builder prune -af` between bundles. `docker system prune -f` after.

## Throughput math

**Pure-encode** throughput on a single L4 (raw `model.encode()` kernel speed, batch size 32):

| Model | Tokens/s | Documents/s (avg 50 tokens) |
|---|---|---|
| v5-text-nano | ~30,000 | ~600 |
| v5-text-small | ~12,000 | ~240 |
| v5-omni-small (text only) | ~6,000 | ~120 |
| reranker-v3 | ~150 doc-query pairs/s | |

(Measure on the customer hardware. These are starting estimates from `scripts/benchmark.py`.)

> **Pure-encode vs end-to-end — don't confuse them.** The table above is the **raw model kernel** speed: `model.encode()` in a tight loop at a fixed batch of 32, with **no HTTP, no per-request tokenization, no concurrency**. It is an upper bound on the model, not what a client sees. (Measured on an L4 the nano kernel actually peaks around **~44k tok/s at batch 128**; the bs32 figure is conservative.) What an *application* gets depends on the server: the stock `:gpu` server serializes concurrent requests and tops out far below this, whereas the **[`:gpu-opt`](#gpu-dynamic-batching--the-gpu-opt-images)** images deliver **27k–36k tok/s end-to-end** for nano — converting most of this kernel ceiling into real served throughput. So "~30k pure-encode" and "~36k end-to-end" are not in conflict: the latter uses larger, better-packed batches than the fixed-bs32 microbenchmark.

For higher throughput:
1. **Batch at the client** *(only needed on the stock `:gpu` / `:cpu` images).* Send 32-256 inputs per request, not one at a time. The **[`:gpu-opt`](#gpu-dynamic-batching--the-gpu-opt-images)** images coalesce concurrent requests server-side, so even one-input-per-request clients saturate the GPU.
2. **Use matryoshka** to truncate output dims at query time if the index dim doesn't need to be full size.
3. **Multiple replicas.** A 4-vCPU + 1xL4 host can run one container. Two hosts -> 2x. Load balance with anything (nginx, HAProxy, ALB).
4. **Bigger GPU.** A10G is ~2x L4, A100 ~4x for these models.
5. **On CPU, pick a bf16-capable host** (Sapphire Rapids / AMX) - the server auto-enables bf16 autocast there for ~2x on embedding models. See [Runtime tuning](#runtime-tuning).

## Frontier: `:gpu-opt` max-throughput mode — 100K+ tok/s on one L4 (nano, single-task)

For maximum single-model throughput, run **`jina-embeddings-v5-text-nano:gpu-opt`** with the single-task env flags (`-e JINA_MERGE_TASK=retrieval -e JINA_LEAN=1 -e JINA_COMPILE=default`), which stack four lossless fp16 levers on top of the `:gpu-opt` default batcher:
1. **LoRA `merge_and_unload`** — bakes one task's adapter into the base weights (exact eval math), removing the per-forward `set_adapter` + LoRA GEMMs (**1.6×**);
2. **`torch.compile` + `emulate_precision_casts`** — fuses RMSNorm/RoPE/SwiGLU while matching eager's exact fp16/fp32 casts so the embedding is unchanged (**1.3×**);
3. **lean serving path** — bypasses sentence-transformers' per-call CPU work via a tokenize → compiled-forward → serializer-thread pipeline;
4. **single tokenization** — tokenize once (with prompt) and reuse the ids for both packing and the forward.

Measured **95,428 tok/s end-to-end on the LOWEST single-L4 box (`g2-standard-4`: 1 L4, 4 vCPU)** — 6.04× the stock server — and **102,195 on the standard `g2-standard-8` (8 vCPU)**, single server process (base64), at **cos_min 0.9999988 vs an fp32 reference** — *more* fp16-faithful than the stock server (0.99987). Pure-encode kernel: 47k → **131k**. 200K on a single L4 is past the chip's lossless ceiling (concurrent CUDA streams give no aggregate gain — bandwidth-saturated — and int8/fp8 collapse quality); scale out for higher aggregate.

```bash
docker run --gpus all -p 8080:8080 \
  -e JINA_MERGE_TASK=retrieval -e JINA_LEAN=1 -e JINA_COMPILE=default \
  ghcr.io/jina-ai/jina-airgap/jina-embeddings-v5-text-nano:gpu-opt
```

**`-small` — 100k via horizontal scaling.** The same env flags work on `jina-embeddings-v5-text-small:gpu-opt`, but at ~3.9× nano's FLOPs/token a *single* L4 tops ~16.5k (a FLOPs wall, not an effort gap; compile is left off as it's latency-unstable on the 28-layer model). For 100k, scale out: **8 replicas on one 8×L4 box (`g2-standard-96`), one per GPU, measured 131,704 tok/s aggregate** — or ~7 single-L4 hosts behind a round-robin LB, or one A100/L40S.

```bash
# small, one replica per GPU on an 8xL4 box (ports 8080-8087), behind any LB:
for g in 0 1 2 3 4 5 6 7; do
  docker run -d --gpus "\"device=$g\"" -p 808$g:8080 \
    -e JINA_MERGE_TASK=retrieval -e JINA_LEAN=1 -e JINA_COMPILE=default \
    ghcr.io/jina-ai/jina-airgap/jina-embeddings-v5-text-small:gpu-opt
done
```

**Caveats:** (1) **single-task** — setting `JINA_MERGE_TASK` fixes the model to one task (other tasks map to it), so it's opt-in; the `:gpu-opt` default leaves it unset and stays multi-task (every task correct). (2) nano clears 100k on the standard `g2-standard-8` (8 vCPU) and does ~95k on the lowest `g2-standard-4` (4 vCPU). (3) First request triggers the compile (warm at startup). (4) **Quality:** no 16-bit small clears cos≥0.9999 vs an fp32 reference — but neither does the stock `:gpu` small (both ~0.99988 vs fp32; it's the 28-layer model's 16-bit floor). The `:gpu-opt` max-throughput small is **cos≥0.9999 vs the stock server** = zero regression vs what's deployed.

## GPU dynamic batching — the `:gpu-opt` images

The stock `:gpu` server runs one `encode()` per request **on the event loop**, so concurrent requests serialize — 32 clients get the same throughput as 1, and you only saturate the GPU by hand-batching 32-256 inputs per request (knob #1 above). The **`:gpu-opt`** tags remove that: a single GPU worker thread **coalesces concurrent requests** and dynamically packs them into length-sorted, token-budgeted batches. Clients can send one input at a time and still saturate the L4.

```bash
docker run --gpus all -p 8080:8080 \
  ghcr.io/jina-ai/jina-airgap/jina-embeddings-v5-text-nano:gpu-opt   # or -small
```

Same weights/deps as `:gpu`, drop-in API, **fp16 by default** (matches the stock `:gpu` dtype — zero dtype-induced drift; per-vector cos-sim 0.9999981 vs fp32, batch-invariant). For best throughput, clients should request **`encoding_format: "base64"`** — byte-identical fp32 output, far cheaper to serialize than a JSON float array (the OpenAI Python/Node SDKs do this by default). Measured **end-to-end over HTTP** on one L4 (`g2-standard-8`), base64:

| traffic pattern | `:gpu` baseline | `:gpu-opt` | speedup |
|---|---|---|---|
| nano, 32 clients × 1 text | 1,267 tok/s | 14,550 | **~11×** |
| nano, 64 clients × mixed | 3,000 | 27,341 | **~9×** |
| nano, peak (bulk) | 16,134 | 36,415 | 2.3× |
| small, 32 clients × 1 text | 454 | 5,176 | **~11×** |
| small, 64 clients × mixed | 1,231 | 8,738 | **~7×** |
| small, peak (bulk) | 6,841 | 10,887 | 1.6× |

p99 latency at 32 concurrent clients drops from ~1.8 s to ~0.14 s (nano). The defaults are already optimal for both text models; tune via env (see [Runtime tuning](#runtime-tuning)). At peak, nano runs at ~82% of its pure-encode GPU ceiling (~44k tok/s) and small at ~82% (~13k). To spend the L4's spare VRAM in the concurrent regime, run **2 replicas** on the same L4 behind a round-robin LB: measured **~1.25× aggregate** (a single process is partly CPU-bound on 8 vCPU). Two is the knee — **3 replicas regress** (they over-subscribe the GPU). Note flash-attn-2 unpadding was evaluated and gives **no gain** here, because the length-sorted batching already leaves almost no padding to remove.

> **Use `encoding_format: "base64"`.** With the default JSON float-array output, the server is serialization-bound and tops out far lower (nano bulk ~21k vs ~36k tok/s). base64 is byte-identical and is what the OpenAI SDK sends by default.

## Runtime tuning

All knobs are environment variables passed at `docker run -e ...`; all have safe auto-detecting defaults.

| Env var | Default | Effect |
|---|---|---|
| `JINA_CPU_AUTOCAST` | `auto` | CPU bf16 autocast. `auto` enables it when the CPU has native bf16 (AMX / AVX512_BF16) **and** a startup probe confirms the loaded model stays accurate (cos-sim >= 0.99 vs fp32). Force with `bf16`, disable with `off`. No effect on GPU. |
| `OMP_NUM_THREADS` | all cores | CPU inference thread count. Lower it to leave cores for other work, or pin it when co-locating multiple containers on one host. |
| `JINA_DTYPE` | `float16` (GPU) | GPU compute dtype: `float16`, `bfloat16`, or `float32`. Use `float32` for jina-bert ALiBi models (v2 family) on GPU if you see NaNs under fp16. On the `:gpu-opt` images the default is `float16` (matches stock; cos-sim 0.9999981 vs fp32, 20× the headroom of bf16 and batch-invariant — bf16 is thinner and load-dependent). No effect on CPU (CPU dtype is controlled by `JINA_CPU_AUTOCAST`). |
| `JINA_BATCH_TOKENS` | `4096` | **`:gpu-opt` only.** Token budget per forward (sum of padded lengths) — the measured throughput knee for v5-text. Lower = tighter padding; higher = bigger batches. `0` = autotune to ~90% VRAM at startup. |
| `JINA_ATTN` | `sdpa` | **`:gpu-opt` only.** Attention impl: `sdpa` (mem-efficient, default), `eager`, or `flash_attention_2`. EuroBERT's float mask means SDPA already gives the win; flash-attn is not installed and would not engage. |
| `JINA_BATCH_WAIT_MS` | `5` | **`:gpu-opt` only.** Request-coalescing window — how long the worker waits to merge concurrent requests into one batch. |
| `JINA_MAX_BATCH_ROWS` | `2048` | **`:gpu-opt` only.** Hard cap on rows per forward; CUDA-OOM backoff splits and retries below this (never truncates inputs). |

Check which path a running container took:

```
docker logs <container> 2>&1 | grep -i "bf16 autocast"
# e.g. "CPU bf16 autocast: ENABLED (probe cos-sim=0.99997)"
```

## Deployment topologies in the customer environment

Where the jina-airgap container sits in a typical customer architecture:

```
  outside  │   customer perimeter (firewall / VPN / ZTNA)
  ─────────┼────────────────────────────────────────────────────
           │
   user  ──┼──► ingress ──► app ──► jina-airgap   ─►  ╳ internet
           │                   │     :8080              (blocked)
           │                   │
           │                   └──► Elasticsearch
           │                          └ (optional inference call)
           │                            back into jina-airgap
```

Three common placements:

- **Sidecar to the app**: jina-airgap and the calling app on the same VM/pod. Lowest latency (localhost). Best when the app needs many embedding calls per request.
- **Shared service**: one jina-airgap host serving multiple apps via internal DNS. Easier to right-size; one place to patch.
- **Behind Elasticsearch**: ES inference service calls jina-airgap at indexing and query time. Apps talk only to ES. Cleanest for search-only stacks.

## Redundancy

Three patterns:

```
  single host           active-active             k8s
  ──────────            ─────────────             ───
                                                  ┌──► pod A
  client ─► jina       client ─► LB ─► host A     │
                                  │     host B    LB ──► pod B
                                  └──► host B     │
                                                  └──► pod N
```

- **Single host** is fine for POC, dev, internal tools. No redundancy.
- **Active-active** with two hosts behind any L4 load balancer. Models are stateless so any request can go to any replica. Use this for production. Maintain spare image tarballs on disk so you can rebuild a host without rebundling.
- **Kubernetes** if the customer is already running it. Each pod is `docker run` with a `Service` and `Deployment`. Persistent volume not needed (model is in the image). NodeSelector for GPU nodes if you mix GPU and CPU.

A ready-to-apply manifest with Namespace + Deployment + Service + HPA + Ingress lives at [`k8s/jina-airgap.yaml`](https://github.com/jina-ai/jina-airgap/blob/main/k8s/jina-airgap.yaml):

```bash
# Load the image on every node (no internal registry needed):
for n in node-1 node-2 node-3; do
  docker save jina/jina-embeddings-v5-text-small:gpu | ssh $n "docker load"
done

kubectl apply -f k8s/jina-airgap.yaml
kubectl -n jina-airgap rollout status deployment/jina-embed
kubectl -n jina-airgap port-forward svc/jina-embed 8080:8080
curl http://localhost:8080/health
```

The manifest includes:

- `Deployment` with 2 replicas, rolling update strategy, GPU `nodeSelector`
- `Service` (ClusterIP) on port 8080
- `HorizontalPodAutoscaler` that scales 2-8 pods based on CPU
- `Ingress` example for nginx-ingress (comment out if not using)
- Readiness probe (30s initial, 60s grace) + liveness probe (90s initial)

To run two models (embed + rerank), copy the Deployment+Service blocks with different names and images.

## Customer-side prerequisites checklist

Before you go on-site or hand over a bundle:

- [ ] Host with Docker 24+ installed
- [ ] (GPU) NVIDIA driver >= 525, CUDA Container Toolkit installed (`nvidia-smi` works in container)
- [ ] Disk: 2-3x the bundle size free
- [ ] Port 8080 (or chosen port) free
- [ ] Network plan: how does the calling app reach this host? localhost / LAN IP / internal DNS?
- [ ] (Optional) Load balancer in front if multi-replica

If the customer has none of this set up, `scripts/bootstrap-gcp.sh` is a template - copy it and adapt for their cloud or on-prem.

## Next

- [Bundling Guide](Bundling-Guide) - how to actually build the .tar.gz
- [Quick Start](Quick-Start) - first-deploy walkthrough
- [Troubleshooting](Troubleshooting) - VRAM OOM, CUDA mismatch, etc
