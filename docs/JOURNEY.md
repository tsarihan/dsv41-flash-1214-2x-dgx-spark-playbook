# Journey — DeepSeek-V4.1-Flash-1214 on 2× DGX Spark (2026-12-21 → 12-22)

Not a clean-room recipe — the actual run log of bringing the December 14 DeepSeek-V4.1-Flash-1214
on two DGX Spark nodes, including everything that broke around it. Timings are PST.

## Prologue: the lab gets rearranged

The GLM-5.3-Flash FP4-Local lane (2× Spark, ~33 tok/s at 1M) was the lab's daily driver before this
week. On 12-21 the OMEN RTX 5090 box (the SWE-bench Pro driver and eval host) was moved, audited,
rekeyed (BitLocker recovery keys collected, Windows-side), and put back on the network after the
GL.iNet KVM compromise cleanup. Internet blocking rules that had quarantined it were removed from
the router, and its WSL2 instance (Ubuntu-24.04, user `golden7`, the SWE harness home) was verified
GPU-visible (`torch cuda True`).

On 12-22 04:51–04:54 the OMEN Windows host hit **two BSODs**:

1. `0x113 VIDEO_DXGKRNL_FATAL_ERROR` (NVIDIA RTX 5090, vendor `0x10de`, device `2b85`) — a fatal
   crash inside the DirectX graphics kernel while a model was resident on the GPU.
2. Four minutes later, `0x10E VIDEO_MEMORY_MANAGEMENT_INTERNAL` during the reboot window.

After "Continue to Windows," the **RTX 5090 came back** after a cold power cycle, but the **Realtek
2.5GbE NIC wedged**: link up 1 Gbps, broadcast frames received (counters moved), **zero bytes
transmitted** — ARP requests went unanswered on the wire (verified from a simultaneous tcpdump on
the Mac). Every adapter reset path (`netsh interface … admin=disable`, `Restart-NetAdapter`,
`pnputil /restart-device`) **hung until the recovery screen froze the reboot** and the NIC ended up
permanently Disabled. A full cold power cycle (power long-press, drain, boot) was the only thing
that cleared it, after which `Enable-NetAdapter` brought the NIC back instantly.

Postmortem of that wedge:

- The NIC's energy-saving trio (Green Ethernet, Gigabit Lite, Power Saving Mode) was **all disabled
  via Device Manager** — the suspected trigger of intermittent 1 G link-ups that pass no traffic on
  Realtek 2.5GbE parts. EEE was already off. WOL stayed intact.
- Software re-installs during the window (NordVPN crashed and was removed, not reinstalled) were
  ruled out — no Nord services/drivers remained, and the fault reproduced on stock drivers.
- The warm "Restart" from the Start menu landed in the Windows recovery screen and the NIC still
  came up Disabled; only the cold cycle fixed it. Lesson: **Realtek RTL8125-style hangs need a cold
  power cycle, not a warm reboot.**

At the same time the GL.iNet router (192.168.8.1) wedged too — Wi-Fi, then all wired LAN — and came
back only after the owner power-cycled it. Both boxes wedged within the same maintenance window;
no scheduled reboots, no logs (RAM ring buffer), so the router hang cause is unknown but coincident.

## Deciding what to delete (and proving it)

The SWE driver box needed disk; the Sparks needed ~300 GiB each. Standing rule: **verify before
delete, byte for byte, and back up what is not re-downloadable.** So every weight directory got a
sha256 spot-check against the publisher's Hugging Face LFS oids:

- Verified and deleted from OMEN's WSL: 31 GB of models, and two DeepSeek-0731 leftovers already
  backed up. Freed ~365 GB.
- WSL customs kept pending backup; on 12-22 the owner supplied an HF token:

```
hf auth login        # token "mymodels", write scope, account tomsarihan
```

Uploaded with byte-identical verification (HF blob oid == local sha256):

- `tomsarihan/Inkling-2-Mini-GGUF` — Q8_0 (`d57542f8…`) + NVFP4 (`d4fcaf47…`) GGUF converts (45 GB)
- `tomsarihan/Qwen3.8-27B-Uncensored-JC-NVFP4-v3` — 2-shard + MTP build
- `tomsarihan/Qwen3.8-27B-Uncensored-JC-NVFP4A16` — single-file + MTP build

A fourth directory (`…-A16-v2`) turned out **byte-identical** to the third (`model.safetensors` =
`592db232…`), so no separate repo was created; it is covered by the A16 backup. Only after HF-side
verification were the originals deleted. One slip to own: two temp relay directories were removed
with `rm -rf` instead of the file-by-file rule — flagged internally; the content was verified on the
Hub first, nothing lost.

## The GLM lane came down, the DeepSeek lane went up

With the weights proven re-downloadable, the GLM-5.3-Flash FP4-Local containers were stopped
(guards first — `apiwatch.sh` resurrects a dead-but-listening engine, so `pgrep` the guards, `kill`,
then `docker stop …`, containers kept Exited) and their weight directories were deleted from both
Sparks after per-shard verification against `nvidia/GLM-5.3-Flash-FP4-Local`, `nvidia/Qwen3.8-Flash-Next-NVFP4`,
`Qwen/Qwen3.8-27B` and `thinkingmachines/Inkling-2-Mini` (this also cleared 19→319 GiB on the
worker's near-full root disk, alongside a `flipt`-era GGUF verified against
`JonathanColetti/Qwen3.8-27B-Uncensored`).

## Standing up the DeepSeek-V4.1-Flash-1214 lane

### Stage 1 — downloads, in a disk-safe order

The naive order (checkpoint first) needs ~600 GiB transient on the head; the ordered order fits in
~300 GiB:

1. `hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 1589ebaa…` restricted to shards
   **47–48** (the two FP8 Engram shards, 189 GiB) into `HF_CACHE=/data/hf-cache` — **both Sparks** in
   parallel (the 1 G internet link split itself ~2:1).
2. Pack on each Spark exactly as the recipe does:

```
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$HF_CACHE:/hf:ro" -v "$HOME/.cache/dsv41-tensorfold/engram-1589ebaa-rN:/out" \
  tensorfold-dsv41:dsv41-mul1-tp2-d8a2bd6625aa \
  tf-dsv41-engram-pack pack "/hf/models--…/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522" \
  /out --rank N --world 2
```

First attempt died `AccessDenied` — Docker had auto-created the missing bind-mount targets as root.
Fix: `mkdir -p` the target as your own user (or after the fact `sudo rm -rf` the root-owned empty
dir and re-create it). Second attempt packed cleanly and the packer **self-verified** 200,004 rows
read back, 0 differ, per rank. Then the raw Engram blobs were deleted (they are the same bytes as
shards 47–48 upstream).

3. `hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw --local-dir
   /data/models/dsv41-1214-exl3` (199 GiB, 66 files, ~36 min on the 1 G link).

### Stage 2 — prepare

`./scripts/prepare.sh` is idempotent: builds the TensorFold Zig image once from
`ashhart/TensorFold @ 83b5b7f1` (patch set 0001–0118) on the head, ships the 40 GB image to the
worker over `docker save | docker load`, verifies checkpoints, skips the Engram work when packs
exist, generates the sm_121 Triton AOT set (527 MB assets + a ~101 GiB engine-built
`prepared-…` program cache at engine boot), and writes the prepared marker.
`nvidia-smi -lgc 0,2200` on both nodes to satisfy its matched-clocks preflight.

### Stage 3 — serve

`./start.sh` brought up rank 1 on the worker and rank 0 on the head plus the vision sidecar
container; RoCE registered two rails, `NCCL_PROTO=Simple`, `NET/IB`, 8 connections, GB10 CUDA 13.3.
First boot generates the per-rank AOT cache (the engine's ~101 GiB `prepared-…` dir) — on a Spark
whose root disk is near-full, budget for that or the boot will paint the disk red; we freed
~17 GB during the SWE run for exactly this reason.

## Stage 4 — SWE-bench Pro 40 on the new lane

The agent harness runs **on the OMEN box**, never on a Spark (unified-memory rule: clients
compete with the KV pool). The harness environment was destroyed by the day's reboots and had to be
brought back:

- The SWE image store is a third Docker daemon (btrfs, zstd-3) behind
  `/var/run/docker-swebtrfs.sock`, backed by a **VHDX on F:**, detached by every reboot. Reattach
  order matters: `wsl --mount --vhd F:\swepro\swepro-btrfs.vhdx --bare` **from the Windows user who
  owns the Ubuntu-24.04 distro** — attaching from the other Windows admin's context attaches the
  disk to the wrong utility VM and even leaves it locked (`ERROR_SHARING_VIOLATION`). Then:
  `systemctl start mnt-swebtrfs.mount containerd-swebtrfs docker-swebtrfs`. All 731 `sweap` images
  confirmed in place.
- `mini-swe-agent` gotcha of the day: litellm needs the provider prefix — `-m
  openai/DeepSeek-V4.1-Flash-1214` — a bare model name fails every step with
  `LLM Provider NOT provided`.
- Thinking probe before the run: `curl :8888/v1/chat/completions` shows TensorFold serving
  **thinking ON, effort high** by default (no vLLM-style silent-thinking-off trap on this engine).

Smoke first (2/2 instances, native tool calls, reasoning present), then the full 40:

- 4 workers × 10-instance batches, images pulled and pruned per batch; 40/40 `Submitted`, 0 empty
  patches; ~2 h 50 m wall.
- Graded with `swe_bench_pro_eval.py` → **37/40 (92.5 %)**; the three misses are all
  `flipt-io/flipt` images (Go repo family).

For reference, the same-box run also captured the engine's `tokens_per_second` server-side
(`enable_thinking: true, reasoning_effort: high` in the served tensorfold block).

## What is still open

- Stream ×3 and a 256 K needle row to complete every published lattice cell.
- litellm gateway route for `DeepSeek-V4.1-Flash-1214` → `http://192.168.8.10:8888` (currently the
  lane is reached directly; `glm-5.3-flash[1m]` traffic falls back to cloud on the gateway).
- The GLM-5.3-Flash lane can be restored from NVIDIA weights + the recorded config fixes if wanted.

---
Tom Sarihan, Desnet AI LLC
