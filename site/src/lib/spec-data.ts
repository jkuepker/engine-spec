import fs from 'node:fs';
import path from 'node:path';
import yaml from 'js-yaml';
import { marked } from 'marked';

export interface ArmatureAdoption {
  status: string;
  submodule_path: string | null;
  pinned_sha: string | null;
  engine_commit: string | null;
  last_verified: string | null;
  adopted_modules: string[];
  notes: string;
}

export interface EngineEntry {
  id: 'stator' | 'dynamo' | 'magneto';
  name: string;
  platform: string;
  host: string;
  remote_url: string;
  armature: ArmatureAdoption;
}

export interface ModelCell {
  status: string;
  quants: string[];
  drafters: string[];
  betterbench_tok_s: number | null;
  gsm8k: number | null;
  last_verified: string | null;
  last_verified_commit: string | null;
  blockers: string[];
  notes: string;
}

export interface ModelEntry {
  id: string;
  display_name: string;
  cells: Record<string, ModelCell>;
}

export interface ApiSurfaceEntry {
  contract: string;
  kind: 'http' | 'cli' | 'api_param' | string;
  cells: Record<string, string>;
  notes: string;
}

export interface SharedLesson {
  id: string;
  title: string;
  engines: string[];
  unanimis_id: string | null;
  do_not_retry: boolean;
  summary: string;
}

export interface ParityMatrix {
  schema_version: number;
  updated_at: string;
  shared_runtimes: Array<{
    id: string;
    remote_url: string;
    head_sha: string;
  }>;
  engines: EngineEntry[];
  models: ModelEntry[];
  api_surface: ApiSurfaceEntry[];
  shared_lessons: SharedLesson[];
}

export interface PublicBenchmark {
  engine: 'stator' | 'dynamo' | 'magneto';
  engineLabel: string;
  hardware: string;
  model: string;
  modelId: string;
  tokPerSec: number;
  gsm8k: number | null;
  quants: string[];
  drafters: string[];
  commit: string | null;
  highlight: string;
}

export interface ContractDoc {
  slug: string;
  title: string;
  subtitle: string;
  html: string;
}

export interface RepoProfile {
  id: 'armature' | 'stator' | 'dynamo' | 'magneto' | 'engine-spec';
  name: string;
  tagline: string;
  badge: string;
  accent: string;
  accentSoft: string;
  hardware: string;
  language: string;
  github: string;
  href: string;
  summary: string;
  heroStats: Array<{ value: string; label: string }>;
  pillars: Array<{ title: string; detail: string; metric?: string }>;
  invariants: string[];
  buildCmd: string;
  servingBinaries: string[];
}

const REPO_ROOT = path.resolve(process.cwd(), '..');

/**
 * Strips private homelab hostnames, local filesystem paths, and internal queue/memory IDs
 * so public pages stay clean, accurate, and marketing-ready.
 */
export function sanitizePublicText(text: string): string {
  return text
    .replace(/[ \t]*\(unanimis\s+[a-f0-9-]+\)/gi, '')
    .replace(/unanimis\s+[a-f0-9-]+/gi, '')
    .replace(/with\s+`?unanimis`?\s+UUID/gi, 'with verification run ID')
    .replace(/[ \t]*\bfleetq\s+#\d+\b/gi, '')
    .replace(/\bspark1\+spark2\b/gi, '2× DGX Spark')
    .replace(/\bspark1\b/gi, 'DGX Spark')
    .replace(/\bspark2\b/gi, 'DGX Spark (Node 2)')
    .replace(/\btatooine\b/gi, 'RDNA 4 Dual-GPU Host')
    .replace(/\bendor\/bespin\b/gi, 'Apple Silicon Workstation')
    .replace(/\bendor\b/gi, 'Apple Silicon')
    .replace(/\bbespin\b/gi, 'Control Node')
    .replace(/\/opt\/code\//g, '')
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/[ \t]+([.,;)])/g, '$1')
    .trim();
}

export const PUBLIC_HARDWARE_LABEL: Record<string, string> = {
  stator: 'NVIDIA Blackwell · DGX Spark (GB10 sm_121a) + 2× RoCEv2 TP',
  dynamo: 'Apple Silicon · M5 Max (Metal 4 + NAX)',
  magneto: 'AMD RDNA 4 · 2× Radeon AI PRO R9700 (gfx1201)',
};

export const PUBLIC_HARDWARE_SHORT: Record<string, string> = {
  stator: 'NVIDIA Blackwell · CUDA sm_121a',
  dynamo: 'Apple Silicon · Metal 4 / NAX',
  magneto: 'AMD RDNA 4 · ROCm / HIP gfx1201',
};

let cachedMatrix: ParityMatrix | null = null;

export function loadParityMatrix(): ParityMatrix {
  if (cachedMatrix) return cachedMatrix;
  const raw = fs.readFileSync(path.join(REPO_ROOT, 'engine-parity.yaml'), 'utf8');
  cachedMatrix = yaml.load(raw) as ParityMatrix;
  return cachedMatrix;
}

export function loadApiContractHtml(): string {
  const raw = fs.readFileSync(path.join(REPO_ROOT, 'api-contract.md'), 'utf8');
  const cleaned = sanitizePublicText(raw);
  return marked.parse(cleaned, { async: false }) as string;
}

export function loadContracts(): ContractDoc[] {
  const dir = path.join(REPO_ROOT, 'contracts');
  if (!fs.existsSync(dir)) return [];
  const files = fs.readdirSync(dir).filter((f) => f.endsWith('.md')).sort();
  return files.map((file) => {
    const raw = fs.readFileSync(path.join(dir, file), 'utf8');
    const lines = raw.split('\n');
    const heading = lines.find((l) => l.startsWith('# '))?.replace(/^#\s+/, '').trim() ?? file;
    const bodyWithoutH1 = lines
      .filter((l, idx) => !(idx === 0 && l.startsWith('# ')))
      .join('\n');
    const cleaned = sanitizePublicText(bodyWithoutH1);
    const slug = file.replace(/\.md$/, '');
    const subtitleMap: Record<string, string> = {
      inkling2: 'Looped MoE · 48 visits · 1M context',
      qwen4: 'Hybrid Gated DeltaNet + Sparse QSA MoE · 35B-A3B',
      muse_glimmer: 'NVFP4 + Parallel-Block DFlash-2 Tree Verify · 30B',
      deepseek_v41: 'CSA2 + Engram + EXL3 Grouped MoE',
      nemochonk: 'Tekken v15 · MXFP4 MoE + FP8 Trunk · 95B-A7B',
    };
    return {
      slug,
      title: heading.replace(/^Contract:\s*/i, '').replace(/`/g, ''),
      subtitle: subtitleMap[slug] ?? 'Cross-engine math & serving contract',
      html: marked.parse(cleaned, { async: false, gfm: true }) as string,
    };
  });
}

export function getPublicBenchmarks(): PublicBenchmark[] {
  const matrix = loadParityMatrix();
  const rows: PublicBenchmark[] = [];
  for (const model of matrix.models) {
    for (const engId of ['magneto', 'stator', 'dynamo'] as const) {
      const cell = model.cells[engId];
      if (!cell || cell.betterbench_tok_s == null) continue;
      rows.push({
        engine: engId,
        engineLabel: engId.charAt(0).toUpperCase() + engId.slice(1),
        hardware: PUBLIC_HARDWARE_SHORT[engId],
        model: model.display_name,
        modelId: model.id,
        tokPerSec: cell.betterbench_tok_s,
        gsm8k: cell.gsm8k,
        quants: cell.quants,
        drafters: cell.drafters,
        commit: cell.last_verified_commit,
        highlight: sanitizePublicText(cell.notes),
      });
    }
  }
  return rows.sort((a, b) => b.tokPerSec - a.tokPerSec);
}

export function getEngineById(id: 'stator' | 'dynamo' | 'magneto'): EngineEntry {
  const matrix = loadParityMatrix();
  const found = matrix.engines.find((e) => e.id === id);
  if (!found) throw new Error(`Unknown engine: ${id}`);
  return found;
}

export function getRepoProfiles(): Record<RepoProfile['id'], RepoProfile> {
  const matrix = loadParityMatrix();
  const armatureHead = matrix.shared_runtimes?.[0]?.head_sha ?? 'main';
  const apiTotal = matrix.api_surface.length;
  const apiAllPass = matrix.api_surface.filter(
    (a) => a.cells.stator === 'pass' && a.cells.dynamo === 'pass' && a.cells.magneto === 'pass'
  ).length;

  return {
    armature: {
      id: 'armature',
      name: 'Armature',
      tagline: 'The pure C++20 CPU serving core shared across every GPU backend.',
      badge: 'Shared Runtime · C++20',
      accent: '#60a5fa',
      accentSoft: 'rgba(96, 165, 250, 0.14)',
      hardware: 'Portable macOS (Clang) & Linux (GCC / Clang) · Zero GPU Headers',
      language: 'Pure C++20 · 3 Dependencies (simdjson, llhttp, fmt)',
      github: 'https://github.com/jkuepker/armature',
      href: 'armature/',
      summary:
        'A zero-Python, zero-GC serving runtime and contract library that cleanly separates portable CPU serving infrastructure from vendor-specific GPU kernels. Plug in any native CUDA, Metal, or ROCm backend behind one strict C++20 interface.',
      heroStats: [
        { value: '0', label: 'GPU or OS headers in public API' },
        { value: '~36K', label: 'Duplicated C++ LOC eliminated' },
        { value: '6', label: 'Zero-cycle static C++20 modules' },
        { value: '3', label: 'External deps (simdjson, llhttp, fmt)' },
      ],
      pillars: [
        {
          title: 'Strict Hardware Boundary',
          metric: 'Pure C++20',
          detail:
            'Never includes CUDA, HIP, Metal, Vulkan, or Objective-C++. Armature speaks exclusively in logical token IDs, logical page IDs, and opaque byte spans while physical KV/state slabs stay inside each GPU engine.',
        },
        {
          title: 'Open String-Keyed Registries',
          metric: 'Extensible',
          detail:
            'Model families, tokenizers, chat templates, and streaming tool-call/reasoning parsers register by string ID—third-party GPU engines can ship new architectures without patching Armature.',
        },
        {
          title: 'OpenAI SSE & Prometheus Contract',
          metric: `${apiAllPass}/${apiTotal} Gates`,
          detail:
            'Unified epoll/kqueue HTTP server, streaming SSE chat completions, JSON schema grammar constraints, /slots & /server_info, and strict vllm:* Prometheus metrics with guaranteed spec_decode_* omission when spec is off.',
        },
        {
          title: 'Frozen Binary Format Parsers',
          metric: 'static_assert ABI',
          detail:
            'Byte-exact STATOR01 / DYNAMO01 v1+v2 bundle headers, FITQ v1.0 containers, and Hugging Face safetensors metadata with pre-allocation bounds checking and deterministic-seed property tests.',
        },
      ],
      invariants: [
        'Zero GPU, Objective-C++, OS, or third-party headers exposed under include/armature/*.hpp',
        'Zero-warning build gate (-Wall -Wextra -Wno-unused-parameter -Werror) on macOS Clang and Linux GCC',
        'Guaranteed omission of vllm:spec_decode_* metrics lines whenever spec_enabled == false',
        'Every bug fix ships with a deterministic-seed randomized property test under tests/property/',
        'Includes a ~300-LOC copyable starter_engine example + CMake find_package(Armature) install export',
      ],
      buildCmd: `cmake -B build -DCMAKE_BUILD_TYPE=Release -DARMATURE_WERROR=ON
cmake --build build -j
(cd build && ctest --output-on-failure)`,
      servingBinaries: ['armature::core', 'armature-reference (starter_engine)'],
    },

    stator: {
      id: 'stator',
      name: 'Stator',
      tagline: 'Native CUDA / PTX / CUTLASS inference engineered for NVIDIA Blackwell.',
      badge: 'NVIDIA Blackwell · CUDA sm_121a',
      accent: '#34d399',
      accentSoft: 'rgba(52, 211, 153, 0.14)',
      hardware: 'NVIDIA DGX Spark (GB10 sm_121a) & 2× Spark TP=2 over ConnectX-7 RoCE',
      language: 'C++20 + CUDA C++ / PTX / CUTLASS',
      github: 'https://github.com/jkuepker/stator',
      href: 'stator/',
      summary:
        'A ground-up pure-native CUDA and Blackwell PTX/CUTLASS multi-model inference engine built on Armature. Designed around the 121 GiB unified LPDDR5X roofline of DGX Spark (GB10) and multi-node tensor parallelism over ConnectX-7 RoCEv2.',
      heroStats: [
        { value: '163.4', label: 'Peak Verified BetterBench tok/s' },
        { value: '98%', label: 'Peak GSM8K-50 Accuracy (49/50)' },
        { value: 'sm_121a', label: 'Warp-Level Blackwell FP4/FP8 MMA' },
        { value: '0', label: 'Host or nvcc warnings (-Werror)' },
      ],
      pillars: [
        {
          title: 'Warp-Level Blackwell MMA',
          metric: 'mxf4nvf4 / FP8',
          detail:
            'Targets sm_121a consumer/edge Blackwell with native warp-level mma.sync.aligned.kind::mxf4nvf4.block_scale, mxf8f6f4, and BF16 tensor ops—avoiding datacenter-only tcgen05/TMEM traps while scaling cleanly to sm_120a/sm_100a.',
        },
        {
          title: 'Filename-Enforced Math Discipline',
          metric: 'IEEE-Strict',
          detail:
            'CMake enforces a hard split: *_mma.cu / *_prefill.cu / *_screen.cu may use fast-math where contracted, while every *_exact.cu decode, verify, sampler, and recurrence kernel compiles strictly IEEE-754 compliant for bitwise T=0 parity.',
        },
        {
          title: 'Multi-Node RoCEv2 Tensor Parallel',
          metric: 'TP=2 ConnectX-7',
          detail:
            'Built-in ConnectX-7 RoCEv2 collectives with coalesced control plane, CUDA graph capture/replay, and zero-Python lockstep rank execution across paired DGX Spark nodes.',
        },
        {
          title: 'Property-Tested Speculative Decoding',
          metric: 'DFlash-2 · MTP · SoloSpec',
          detail:
            'Supports multi-branch tree verification, block-diffusion drafters, MTP, and SoloSpec with --strict-rows-exact ensuring spec=on matches spec=off bitwise at temperature 0.',
        },
      ],
      invariants: [
        'Zero Python, zero PyTorch, and zero GC on the stator-serve / stator-bench hot path',
        '0 host compiler warnings and 0 nvcc warnings under -DSTATOR_WERROR=ON',
        'STACK:0 / LOCAL:0 register discipline enforced on hot compute kernels',
        'Full shared CPU runtime, tokenizer, HTTP/SSE server, and STATOR01 format validation via third_party/armature',
      ],
      buildCmd: `cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTATOR_WERROR=ON
cmake --build build -j4
(cd build && ctest --output-on-failure)`,
      servingBinaries: ['stator-serve', 'stator-bench'],
    },

    dynamo: {
      id: 'dynamo',
      name: 'Dynamo',
      tagline: 'Zero-JIT Metal 4 & NAX inference built natively for Apple Silicon.',
      badge: 'Apple Silicon · Metal 4 / NAX',
      accent: '#38bdf8',
      accentSoft: 'rgba(56, 189, 248, 0.14)',
      hardware: 'Apple Silicon (M5 Max · Unified Memory + Metal 4 NAX)',
      language: 'C++20 / Objective-C++20 + Offline Metal 4.0 (.metallib)',
      github: 'https://github.com/jkuepker/dynamo',
      href: 'dynamo/',
      summary:
        'A ground-up macOS Metal 4 and mpp::tensor_ops NAX multi-model inference engine built on Armature. Every shader is compiled offline into .metallib archives—zero runtime JIT, zero MLX, zero Python, and zero-bit golden-dump drift.',
      heroStats: [
        { value: '153.7', label: 'Peak DynamoQ BetterBench tok/s' },
        { value: '0-bit', label: 'Golden-Dump Parity Verified' },
        { value: '0 ms', label: 'Runtime Shader JIT Latency' },
        { value: '30/30', label: 'Native Metal & Contract Tests Pass' },
      ],
      pillars: [
        {
          title: 'Offline-Compiled Metal 4.0 + NAX',
          metric: '.metallib',
          detail:
            'Compiles every Metal 4.0 / 4.1 kernel ahead of time using Xcode Metal toolchains and mpp::tensor_ops NAX matrix multiply pipelines—instant server startup with zero shader compilation stutters.',
        },
        {
          title: 'Unified-Memory & SLC Engineering',
          metric: '540+ GB/s SLC',
          detail:
            'Explicit Metal residency sets, zero-copy mmap weight loading with F_NOCACHE direct SSD prefix caching, and hardware-measured System Level Cache optimization for MoE decode and verification.',
        },
        {
          title: 'Multi-Format Low-Bit Quantization',
          metric: 'DynamoQ · FITQ · FP8',
          detail:
            'Native kernels for DynamoQ (WHT Int2/Int4/Int8), FITQ trellis codes, FP8-Block128, EXL3, and NVFP4 with full SHA-256 container integrity verification backed by Armature.',
        },
        {
          title: 'Native Speculative Decoding Suite',
          metric: 'NAX-Draft-16 · DFlash-2',
          detail:
            'Combines suffix-automaton lookup, MTP, DSpark, DFlash-2, NAX-Draft-16 lite-tree verification, and SoloSpec under deterministic T=0 parity gates.',
        },
      ],
      invariants: [
        'Pure C++20 / Objective-C++20 (ARC) + offline .metallib; zero Python, zero MLX, zero GC while serving',
        'Zero Objective-C++ or Metal headers leak into third_party/armature',
        '0 C++, Objective-C++, and Metal compiler warnings under -DDYNAMO_WERROR=ON',
        'Bitwise 0-bit golden-dump regression gate plus live OpenAI/SSE & Prometheus verification',
      ],
      buildCmd: `cmake -B build -DCMAKE_BUILD_TYPE=Release -DDYNAMO_WERROR=ON
cmake --build build -j$(sysctl -n hw.ncpu)
(cd build && ctest --output-on-failure)`,
      servingBinaries: ['dynamo-serve', 'dynamo-bench'],
    },

    magneto: {
      id: 'magneto',
      name: 'Magneto',
      tagline: 'Zero-spill ROCm/HIP inference pushing AMD RDNA 4 to the hardware limit.',
      badge: 'AMD RDNA 4 · ROCm / HIP gfx1201',
      accent: '#fb7185',
      accentSoft: 'rgba(251, 113, 133, 0.14)',
      hardware: 'AMD Radeon AI PRO R9700 (gfx1201 · 2× RDNA 4 PCIe Gen5 P2P)',
      language: 'C++20 + ROCm / HIP / hipBLASLt / rocWMMA',
      github: 'https://github.com/jkuepker/magneto',
      href: 'magneto/',
      summary:
        'A ground-up discrete-VRAM C++20 + ROCm/HIP inference engine engineered specifically for AMD RDNA 4 (gfx1201). Enforces zero register spills across 100% of HIP kernels, delivering 312+ tok/s on 35B-class MoE models across paired R9700 GPUs.',
      heroStats: [
        { value: '312.1', label: 'Verified BetterBench tok/s (TP=2)' },
        { value: '0', label: 'Register Spills (PRIV=0 VSP=0 SSP=0)' },
        { value: '12.6K', label: 'Peak 8K Prefill tok/s (TP=2)' },
        { value: '96%', label: 'Verified GSM8K Accuracy' },
      ],
      pillars: [
        {
          title: '100% Zero-Spill Kernel Gate',
          metric: 'PRIV=0 VSP=0 SSP=0',
          detail:
            'Every single .hip compute kernel is ISA-audited for zero private segment usage, zero VGPR spills, and zero SGPR spills—plus LDS-only barriers (g_inv=0) to avoid global L0/L1 cache flushes.',
        },
        {
          title: 'Discrete-VRAM HAL & pread Streaming',
          metric: 'Zero mmap GPU Weights',
          detail:
            'Strict DeviceBuffer/DeviceView isolation with zero host_ptr assumptions. Weights stream via pread -> 64 MiB pinned staging -> hipMemcpyAsync inside a 512 MiB PinnedPool cap and pre-allocated DeviceArena.',
        },
        {
          title: 'RDNA 4 WMMA + IEEE-Strict SIMT Split',
          metric: '383 TF FP8 / 191 TF BF16',
          detail:
            'Uses wave32 IEEE-strict SIMT kernels for R=1..8 decode & verify (0-bit rows_exact parity), switching seamlessly to native RDNA 4 FP8/BF16 WMMA and hipBLASLt for prefill and large batches.',
        },
        {
          title: 'Explicit Multi-GPU P2P (TP=2 / DP=2 / EP=2)',
          metric: 'PCIe Gen5 P2P',
          detail:
            'Zero process-global GPU singletons: every arena, stream, HipGraph cache, and BLASLt context binds to an explicit HipDevice(device_id) for clean dual-R9700 tensor, expert, and data parallelism.',
        },
      ],
      invariants: [
        'Zero <hip/hip_runtime.h> leakage into public include/magneto/ or third_party/armature',
        'PRIV=0, VSP=0, SSP=0 zero-spill gate across 100% of compiled .hip kernels',
        'Zero runtime GPU allocations during serving (startup DeviceArena, KV slabs, and recurrent state)',
        'BF16 WMMA attention with FP32 accumulation (never FP8 attention) for guaranteed KL21 quality',
      ],
      buildCmd: `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \\
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DGPU_TARGETS=gfx1201
cmake --build build -j
ctest --test-dir build --output-on-failure -L cpu`,
      servingBinaries: ['magneto-serve', 'magneto-bench'],
    },

    'engine-spec': {
      id: 'engine-spec',
      name: 'Engine-Spec',
      tagline: 'Single source of truth for cross-engine parity, math contracts, and verification.',
      badge: 'Contracts & Verification · Python Stdlib',
      accent: '#fbbf24',
      accentSoft: 'rgba(251, 191, 36, 0.14)',
      hardware: 'Coordinates Stator (CUDA), Dynamo (Metal 4), Magneto (ROCm) & Armature',
      language: 'YAML Spec + Markdown Contracts + Zero-Dep Python 3 Runners',
      github: 'https://github.com/jkuepker/engine-spec',
      href: 'spec/',
      summary:
        'The canonical cross-engine contract repository that keeps all three native GPU engines honest. Houses the machine-readable parity matrix, OpenAI/CLI serving contract, per-model math specifications, Do-Not-Retry engineering lessons, and zero-dependency validation runners.',
      heroStats: [
        { value: `${apiAllPass}/${apiTotal}`, label: 'API & CLI Contracts Passing' },
        { value: '5', label: 'Stdlib Python Validation Runners' },
        { value: `${matrix.shared_lessons.length}`, label: 'Documented Do-Not-Retry Lessons' },
        { value: armatureHead, label: 'Tracked Armature Core SHA' },
      ],
      pillars: [
        {
          title: 'Machine-Readable Parity Matrix',
          metric: 'engine-parity.yaml',
          detail:
            'Tracks supported architectures, quantization tiers, speculative drafters, BetterBench throughput, GSM8K gates, exact verified commit SHAs, and Armature adoption across every backend.',
        },
        {
          title: 'Zero-Dependency Validation Suite',
          metric: 'Python 3 Stdlib',
          detail:
            'Five executable runners—contract_check.py, t0_parity.py, kl21_gate.py, golden_compare.py, and validate_matrix.py—work anywhere with zero pip installs and ship with an 18-test offline unittest suite.',
        },
        {
          title: 'Consolidated Per-Model Math Contracts',
          metric: 'contracts/*.md',
          detail:
            'Pins exact layer geometry, tokenizer special IDs, KV/state layouts, quantization formats, and quality gates so every backend implements identical math.',
        },
        {
          title: 'Cross-Platform Engineering Memory',
          metric: 'shared_lessons',
          detail:
            'Captures decisive wins and hard-won Do-Not-Retry losers (like SVD lm_head screening or FP8 attention) so no GPU engine repeats a dead end.',
        },
      ],
      invariants: [
        'Every benchmark & quality number ties to an exact verified commit SHA (drift scanner flags stale_matrix)',
        'Zero weights, build artifacts, secrets, or tokens stored in the repository',
        'Strict OpenAI /v1/models, /v1/chat/completions, /slots, /server_info, /metrics & --strict-rows-exact contract',
        'This entire public website builds automatically from engine-parity.yaml and contracts/*.md on push',
      ],
      buildCmd: `python3 -m unittest discover -s tests -v
python3 runners/validate_matrix.py --live-repos
python3 runners/contract_check.py --url http://127.0.0.1:8080`,
      servingBinaries: [
        'runners/contract_check.py',
        'runners/t0_parity.py',
        'runners/kl21_gate.py',
        'runners/golden_compare.py',
        'runners/validate_matrix.py',
      ],
    },
  };
}
