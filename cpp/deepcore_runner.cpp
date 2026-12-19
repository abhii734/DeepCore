// Standalone C++20 CUDA Driver + NVRTC host runner for DeepCore execution plans.
// Loads nvcuda and nvrtc dynamically at runtime to execute generated kernels and
// DeepCore's liveness-planned device buffers without Python dispatch overhead.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
using LibHandle = HMODULE;
#else
#include <dlfcn.h>
using LibHandle = void*;
#endif

namespace {

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUevent = void*;
using CUstream = void*;
using CUdeviceptr = std::uint64_t;

using nvrtcResult = int;
using nvrtcProgram = void*;

constexpr CUresult CUDA_SUCCESS_CODE = 0;
constexpr nvrtcResult NVRTC_SUCCESS_CODE = 0;

struct CudaApi {
  LibHandle nvcuda_lib = nullptr;
  LibHandle nvrtc_lib = nullptr;

  CUresult (*cuInit)(unsigned int) = nullptr;
  CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
  CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
  CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
  CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
  CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
  CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
  CUresult (*cuCtxSynchronize)() = nullptr;
  CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
  CUresult (*cuModuleUnload)(CUmodule) = nullptr;
  CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
  CUresult (*cuMemAlloc)(CUdeviceptr*, std::size_t) = nullptr;
  CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
  CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, std::size_t) = nullptr;
  CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, std::size_t) = nullptr;
  CUresult (*cuLaunchKernel)(
      CUfunction, unsigned int, unsigned int, unsigned int,
      unsigned int, unsigned int, unsigned int,
      unsigned int, CUstream, void**, void**) = nullptr;
  CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
  CUresult (*cuEventDestroy)(CUevent) = nullptr;
  CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
  CUresult (*cuEventSynchronize)(CUevent) = nullptr;
  CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;

  nvrtcResult (*nvrtcCreateProgram)(
      nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
  nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
  nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, std::size_t*) = nullptr;
  nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
  nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, std::size_t*) = nullptr;
  nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
  nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
  const char* (*nvrtcGetErrorString)(nvrtcResult) = nullptr;

  static LibHandle load_lib(const std::string& path) {
#ifdef _WIN32
    return LoadLibraryA(path.c_str());
#else
    return dlopen(path.c_str(), RTLD_LAZY);
#endif
  }

  static void close_lib(LibHandle lib) {
    if (!lib) return;
#ifdef _WIN32
    FreeLibrary(lib);
#else
    dlclose(lib);
#endif
  }

  template <typename Fn>
  static void load_sym(LibHandle lib, const char* name, Fn& target) {
#ifdef _WIN32
    FARPROC proc = GetProcAddress(lib, name);
    target = reinterpret_cast<Fn>(proc);
#else
    void* proc = dlsym(lib, name);
    target = reinterpret_cast<Fn>(proc);
#endif
    if (!target) {
      throw std::runtime_error(std::string("Failed to resolve symbol: ") + name);
    }
  }

  void init(const std::string& nvrtc_hint) {
#ifdef _WIN32
    nvcuda_lib = load_lib("nvcuda.dll");
    if (!nvcuda_lib) {
      throw std::runtime_error("Could not load nvcuda.dll");
    }
    if (!nvrtc_hint.empty()) {
      nvrtc_lib = load_lib(nvrtc_hint);
    }
    if (!nvrtc_lib) {
      nvrtc_lib = load_lib("nvrtc64_120_0.dll");
    }
#else
    nvcuda_lib = load_lib("libcuda.so.1");
    if (!nvcuda_lib) {
      nvcuda_lib = load_lib("libcuda.so");
    }
    if (!nvcuda_lib) {
      throw std::runtime_error("Could not load libcuda.so");
    }
    if (!nvrtc_hint.empty()) {
      nvrtc_lib = load_lib(nvrtc_hint);
    }
    if (!nvrtc_lib) {
      nvrtc_lib = load_lib("libnvrtc.so");
    }
    if (!nvrtc_lib) {
      nvrtc_lib = load_lib("libnvrtc.so.12");
    }
#endif
    if (!nvrtc_lib) {
      throw std::runtime_error("Could not load NVRTC shared library");
    }

    load_sym(nvcuda_lib, "cuInit", cuInit);
    load_sym(nvcuda_lib, "cuDeviceGet", cuDeviceGet);
    load_sym(nvcuda_lib, "cuDeviceGetAttribute", cuDeviceGetAttribute);
    load_sym(nvcuda_lib, "cuDeviceGetName", cuDeviceGetName);
    load_sym(nvcuda_lib, "cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain);
    load_sym(nvcuda_lib, "cuDevicePrimaryCtxRelease", cuDevicePrimaryCtxRelease);
    load_sym(nvcuda_lib, "cuCtxSetCurrent", cuCtxSetCurrent);
    load_sym(nvcuda_lib, "cuCtxSynchronize", cuCtxSynchronize);
    load_sym(nvcuda_lib, "cuModuleLoadData", cuModuleLoadData);
    load_sym(nvcuda_lib, "cuModuleUnload", cuModuleUnload);
    load_sym(nvcuda_lib, "cuModuleGetFunction", cuModuleGetFunction);
    load_sym(nvcuda_lib, "cuMemAlloc_v2", cuMemAlloc);
    load_sym(nvcuda_lib, "cuMemFree_v2", cuMemFree);
    load_sym(nvcuda_lib, "cuMemcpyHtoD_v2", cuMemcpyHtoD);
    load_sym(nvcuda_lib, "cuMemcpyDtoH_v2", cuMemcpyDtoH);
    load_sym(nvcuda_lib, "cuLaunchKernel", cuLaunchKernel);
    load_sym(nvcuda_lib, "cuEventCreate", cuEventCreate);
    load_sym(nvcuda_lib, "cuEventDestroy_v2", cuEventDestroy);
    load_sym(nvcuda_lib, "cuEventRecord", cuEventRecord);
    load_sym(nvcuda_lib, "cuEventSynchronize", cuEventSynchronize);
    load_sym(nvcuda_lib, "cuEventElapsedTime", cuEventElapsedTime);

    load_sym(nvrtc_lib, "nvrtcCreateProgram", nvrtcCreateProgram);
    load_sym(nvrtc_lib, "nvrtcCompileProgram", nvrtcCompileProgram);
    load_sym(nvrtc_lib, "nvrtcGetProgramLogSize", nvrtcGetProgramLogSize);
    load_sym(nvrtc_lib, "nvrtcGetProgramLog", nvrtcGetProgramLog);
    load_sym(nvrtc_lib, "nvrtcGetPTXSize", nvrtcGetPTXSize);
    load_sym(nvrtc_lib, "nvrtcGetPTX", nvrtcGetPTX);
    load_sym(nvrtc_lib, "nvrtcDestroyProgram", nvrtcDestroyProgram);
    load_sym(nvrtc_lib, "nvrtcGetErrorString", nvrtcGetErrorString);
  }

  ~CudaApi() {
    close_lib(nvrtc_lib);
    close_lib(nvcuda_lib);
  }
};

void check_cu(CUresult res, const char* context) {
  if (res != CUDA_SUCCESS_CODE) {
    throw std::runtime_error(std::string(context) + " failed with CUresult=" + std::to_string(res));
  }
}

void check_nvrtc(const CudaApi& api, nvrtcResult res, const char* context) {
  if (res != NVRTC_SUCCESS_CODE) {
    const char* msg = api.nvrtcGetErrorString ? api.nvrtcGetErrorString(res) : "unknown";
    throw std::runtime_error(std::string(context) + " failed: " + msg);
  }
}

std::string read_text_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Cannot open text file: " + path);
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::vector<char> read_binary_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Cannot open binary file: " + path);
  }
  std::size_t size = static_cast<std::size_t>(in.tellg());
  in.seekg(0, std::ios::beg);
  std::vector<char> buffer(size);
  if (size > 0 && !in.read(buffer.data(), static_cast<std::streamsize>(size))) {
    throw std::runtime_error("Failed reading binary file: " + path);
  }
  return buffer;
}

void write_binary_file(const std::string& path, const std::vector<char>& data) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Cannot write binary file: " + path);
  }
  if (!data.empty()) {
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
  }
}

struct BufferSpec {
  int id;
  std::size_t nbytes;
};

struct TensorBlobSpec {
  std::string name;
  std::size_t nbytes;
  std::string path;
};

struct OpSpec {
  std::string node_id;
  std::string kind;  // elementwise | gemm | slice | sum_full
  std::string kernel_name;
  unsigned int grid_x = 1;
  unsigned int grid_y = 1;
  unsigned int block_x = 1;
  unsigned int block_y = 1;
  int out_buf_id = -1;
  std::vector<int> scalar_args;
  std::vector<std::string> input_ids;
};

struct OpMetaSpec {
  std::string node_id;
  std::string config_id;
  std::string precision;
  std::string io_dtype;
  int static_smem_bytes = 0;
  int dynamic_smem_bytes = 0;
  int min_cc = 0;
  std::string target_arch;
};

struct WorkspaceSpec {
  int id = -1;
  std::string dtype;
  std::size_t aligned_bytes = 0;
  std::size_t raw_bytes = 0;
  std::size_t alignment_bytes = 256;
};

struct SplitKMetaSpec {
  std::string node_id;
  std::string config_id;
  std::string precision;
  std::string io_dtype;
  int num_splits = 1;
  std::int64_t bh = 0;
  std::int64_t sk = 0;
  int head_dim = 0;
  std::int64_t valid_k = 0;
  int causal = 0;
  int has_causal_offset = 0;
  std::int64_t causal_offset = -1;
  int ws_id = -1;
  std::int64_t offset_po = 0;
  std::int64_t offset_pm = 0;
  std::int64_t offset_pl = 0;
  int static_smem_bytes = 0;
  int min_cc = 0;
  std::string target_arch;
  std::string merge_kernel_name;
  unsigned int merge_grid_x = 0;
  unsigned int merge_block_x = 0;
};

struct OutputSpec {
  std::string name;
  int buf_id;
  std::size_t nbytes;
  std::string path;
};

struct SplitKProdFallbackSpec {
  std::string kernel_name;
  unsigned int grid_x = 0;
  unsigned int grid_y = 0;
  unsigned int block_x = 0;
  unsigned int block_y = 0;
  int static_smem_bytes = 0;
  int min_cc = 0;
};

struct Plan {
  std::string cuda_source_path;
  std::vector<BufferSpec> buffers;
  std::vector<WorkspaceSpec> workspaces;
  std::vector<TensorBlobSpec> constants;
  std::vector<TensorBlobSpec> inputs;
  std::unordered_map<std::string, OpMetaSpec> op_meta;
  std::unordered_map<std::string, SplitKMetaSpec> splitk_meta;
  std::unordered_map<std::string, std::string> splitk_fallback;
  std::unordered_map<std::string, SplitKProdFallbackSpec> splitk_prod_fallback;
  std::vector<OpSpec> ops;
  std::vector<OutputSpec> outputs;
};

bool is_valid_identifier(const std::string& s) {
  if (s.empty() || s.size() > 128) return false;
  for (char c : s) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_';
    if (!ok) return false;
  }
  return true;
}

void validate_plan_structure(const Plan& plan) {
  std::unordered_map<std::string, std::size_t> value_nbytes;
  for (const auto& c : plan.constants) {
    value_nbytes[c.name] = c.nbytes;
  }
  for (const auto& inp : plan.inputs) {
    value_nbytes[inp.name] = inp.nbytes;
  }
  std::unordered_map<int, std::size_t> buf_nbytes;
  for (const auto& b : plan.buffers) {
    buf_nbytes[b.id] = b.nbytes;
  }

  std::unordered_map<std::string, const OpSpec*> ops_by_id;
  for (const auto& op : plan.ops) {
    if (ops_by_id.count(op.node_id)) {
      throw std::runtime_error("Duplicate OP record for node '" + op.node_id + "'");
    }
    ops_by_id[op.node_id] = &op;
    if (buf_nbytes.count(op.out_buf_id) == 0) {
      throw std::runtime_error(
          "OP '" + op.node_id + "' references unknown output buffer " +
          std::to_string(op.out_buf_id));
    }
    if (op.grid_x > 2147483647u) {
      throw std::runtime_error(
          "Op '" + op.node_id + "' grid_x (" + std::to_string(op.grid_x) +
          ") exceeds CUDA limit 2147483647");
    }
    if (op.grid_y > 65535u) {
      throw std::runtime_error(
          "Op '" + op.node_id + "' grid_y (" + std::to_string(op.grid_y) +
          ") exceeds CUDA limit 65535");
    }
    if (op.block_x == 0 || op.block_y == 0 || op.block_x > 1024u || op.block_y > 1024u ||
        static_cast<std::uint64_t>(op.block_x) * op.block_y > 1024ull) {
      throw std::runtime_error(
          "Op '" + op.node_id + "' block dimensions (" + std::to_string(op.block_x) + "x" +
          std::to_string(op.block_y) + ") violate CUDA thread limits");
    }
    value_nbytes[op.node_id] = buf_nbytes.at(op.out_buf_id);
  }

  for (const auto& kv : plan.op_meta) {
    const OpMetaSpec& m = kv.second;
    if (ops_by_id.count(m.node_id) == 0) {
      throw std::runtime_error("Orphan META record references unknown OP '" + m.node_id + "'");
    }
    if (!is_valid_identifier(m.config_id)) {
      throw std::runtime_error("Invalid configuration identifier in META: '" + m.config_id + "'");
    }
    if (m.precision != "fp32" && m.precision != "tf32" && m.precision != "fp16") {
      throw std::runtime_error(
          "Unsupported precision '" + m.precision + "' in META for '" + m.node_id + "'");
    }
    if (m.io_dtype != "float32" && m.io_dtype != "float16") {
      throw std::runtime_error(
          "Unsupported io_dtype '" + m.io_dtype + "' in META for '" + m.node_id + "'");
    }
    if (m.io_dtype == "float16" && m.precision != "fp16") {
      throw std::runtime_error(
          "Invalid precision/io_dtype combination ('" + m.precision + "', '" + m.io_dtype +
          "') in META for '" + m.node_id + "'");
    }
    if (m.precision == "fp32" && m.io_dtype != "float32") {
      throw std::runtime_error(
          "Invalid precision/io_dtype combination ('fp32', '" + m.io_dtype +
          "') in META for '" + m.node_id + "'");
    }
    if (m.min_cc < 0 || m.min_cc > 999) {
      throw std::runtime_error(
          "Invalid min_cc " + std::to_string(m.min_cc) + " in META for '" + m.node_id + "'");
    }
    if ((m.precision == "tf32" || m.precision == "fp16") && m.min_cc < 80) {
      throw std::runtime_error(
          "Tensor Core META config '" + m.config_id + "' requires min_cc >= 80");
    }
    if (m.static_smem_bytes < 0) {
      throw std::runtime_error(
          "Negative static_smem_bytes in META for '" + m.node_id + "'");
    }
    if (m.dynamic_smem_bytes != 0) {
      throw std::runtime_error(
          "Kernel config '" + m.config_id + "' requires dynamic SMEM (" +
          std::to_string(m.dynamic_smem_bytes) +
          " B), which is disabled in this static-SMEM runner");
    }
    if (!is_valid_identifier(m.target_arch)) {
      throw std::runtime_error("Invalid target_arch in META: '" + m.target_arch + "'");
    }

    const OpSpec& op = *ops_by_id.at(m.node_id);
    if (op.kind == "attention") {
      if (op.scalar_args.size() != 4 && op.scalar_args.size() != 5) {
        throw std::runtime_error(
            "Attention OP '" + op.node_id + "' requires 4 or 5 scalar arguments");
      }
      const std::int64_t bh = op.scalar_args[0];
      const std::int64_t sq = op.scalar_args[1];
      const std::int64_t sk = op.scalar_args[2];
      if (bh < 0 || sq < 0 || sk < 0) {
        throw std::runtime_error(
            "Attention OP '" + op.node_id + "' has negative dimension argument");
      }
      if (op.scalar_args.size() == 5) {
        const std::int64_t causal_offset = op.scalar_args[4];
        if (causal_offset < 0 || causal_offset > 2147483647LL) {
          throw std::runtime_error(
              "Attention OP '" + op.node_id + "' causal_offset out of range [0, 2147483647]");
        }
        if (sq > 0 && causal_offset > 2147483647LL - (sq - 1)) {
          throw std::runtime_error(
              "Attention OP '" + op.node_id + "' q_idx + causal_offset overflows int32");
        }
      }
      if (bh > 65535) {
        throw std::runtime_error(
            "Attention OP '" + op.node_id + "' bh (" + std::to_string(bh) +
            ") exceeds CUDA grid_y limit 65535");
      }
      if (bh > 0 && sq > 0 && static_cast<std::int64_t>(op.grid_y) != bh) {
        throw std::runtime_error(
            "Attention OP '" + op.node_id + "' grid_y does not match bh");
      }
      if (bh > 0 && sq > 0 && bh > 2147483647LL / sq) {
        throw std::runtime_error(
            "Attention OP '" + op.node_id + "' exceeds int32.max index bound (bh*sq)");
      }
      if (bh > 0 && sk > 0 && bh > 2147483647LL / sk) {
        throw std::runtime_error(
            "Attention OP '" + op.node_id + "' exceeds int32.max index bound (bh*sk)");
      }
      const std::size_t elem_size = (m.io_dtype == "float16") ? 2u : 4u;
      const std::size_t out_bytes = buf_nbytes.at(op.out_buf_id);
      if (out_bytes / elem_size > 2147483647ull) {
        throw std::runtime_error(
            "Attention OP '" + op.node_id + "' output exceeds int32.max element count");
      }
      for (const auto& in_id : op.input_ids) {
        auto vit = value_nbytes.find(in_id);
        if (vit == value_nbytes.end()) {
          throw std::runtime_error(
              "Attention OP '" + op.node_id + "' references unknown input '" + in_id + "'");
        }
        if (vit->second / elem_size > 2147483647ull) {
          throw std::runtime_error(
              "Attention OP '" + op.node_id + "' input '" + in_id +
              "' exceeds int32.max element count");
        }
      }
    }
  }

  std::unordered_map<int, const WorkspaceSpec*> ws_by_id;
  for (const auto& ws : plan.workspaces) {
    if (ws.id < 0) {
      throw std::runtime_error("WORKSPACE id must be non-negative: " + std::to_string(ws.id));
    }
    if (ws_by_id.count(ws.id)) {
      throw std::runtime_error("Duplicate WORKSPACE record for id " + std::to_string(ws.id));
    }
    if (ws.dtype != "float32") {
      throw std::runtime_error(
          "WORKSPACE " + std::to_string(ws.id) + " must use float32 dtype, got '" + ws.dtype + "'");
    }
    if (ws.alignment_bytes < 4 || (ws.alignment_bytes & (ws.alignment_bytes - 1)) != 0) {
      throw std::runtime_error(
          "WORKSPACE " + std::to_string(ws.id) + " alignment must be a power of two >= 4");
    }
    if (ws.aligned_bytes > 2147483647ull || ws.raw_bytes > ws.aligned_bytes) {
      throw std::runtime_error(
          "WORKSPACE " + std::to_string(ws.id) + " size bounds invalid (raw > aligned or > int32.max)");
    }
    if (ws.aligned_bytes % ws.alignment_bytes != 0) {
      throw std::runtime_error(
          "WORKSPACE " + std::to_string(ws.id) + " aligned_bytes not divisible by alignment_bytes");
    }
    ws_by_id[ws.id] = &ws;
  }

  for (const auto& kv : plan.splitk_meta) {
    const SplitKMetaSpec& sm = kv.second;
    if (ops_by_id.count(sm.node_id) == 0) {
      throw std::runtime_error("Orphan SPLITK_META references unknown OP '" + sm.node_id + "'");
    }
    const OpSpec& op = *ops_by_id.at(sm.node_id);
    if (op.kind != "attention_splitk") {
      throw std::runtime_error(
          "SPLITK_META for '" + sm.node_id + "' requires op kind 'attention_splitk', got '" +
          op.kind + "'");
    }
    if (plan.op_meta.count(sm.node_id)) {
      throw std::runtime_error(
          "OP '" + sm.node_id + "' cannot carry both META and SPLITK_META records");
    }
    if (!is_valid_identifier(sm.config_id) || !is_valid_identifier(sm.target_arch)) {
      throw std::runtime_error("Invalid identifier in SPLITK_META for '" + sm.node_id + "'");
    }
    const bool ok_fp32 = (sm.precision == "fp32" && sm.io_dtype == "float32");
    const bool ok_fp16 = (sm.precision == "fp16" && sm.io_dtype == "float16");
    if (!ok_fp32 && !ok_fp16) {
      throw std::runtime_error(
          "Unsupported split-K precision/io_dtype ('" + sm.precision + "', '" + sm.io_dtype +
          "') in SPLITK_META for '" + sm.node_id + "'");
    }
    if (sm.head_dim != 32 && sm.head_dim != 64 && sm.head_dim != 128) {
      throw std::runtime_error(
          "Unsupported split-K head_dim " + std::to_string(sm.head_dim) + " for '" + sm.node_id + "'");
    }
    const bool is_bh1_fp32_cfg =
        (sm.config_id == "decode_splitk_fp32_d32_w4_bh1_s32_exp" ||
         sm.config_id == "decode_splitk_fp32_d64_w4_bh1_s32_exp" ||
         sm.config_id == "decode_splitk_fp32_d128_w4_bh1_s32_exp");
    const bool is_bh1_fp16_cfg =
        (sm.config_id == "decode_splitk_fp16_in16_d32_w4_bh1_s64_exp" ||
         sm.config_id == "decode_splitk_fp16_in16_d64_w4_bh1_s64_exp" ||
         sm.config_id == "decode_splitk_fp16_in16_d128_w4_bh1_s64_exp");
    const bool is_vec_d32_cfg =
        (sm.config_id == "decode_splitk_fp16_in16_d32_vec_h4_4k_sw8_w4_exp");
    const bool is_bh1_exp_cfg = is_bh1_fp32_cfg || is_bh1_fp16_cfg;
    if (is_vec_d32_cfg) {
      if (!ok_fp16) {
        throw std::runtime_error(
            "Experimental vectorized d=32 split-K config '" + sm.config_id +
            "' requires ('fp16', 'float16')");
      }
      if (sm.head_dim != 32) {
        throw std::runtime_error(
            "Experimental vectorized d=32 split-K config '" + sm.config_id +
            "' requires head_dim=32, got " + std::to_string(sm.head_dim));
      }
      if (sm.bh == 1) {
        throw std::runtime_error(
            "Experimental vectorized d=32 split-K config '" + sm.config_id +
            "' requires bh != 1 (Candidate A owns bh == 1)");
      }
      const bool has_exp_fb = plan.splitk_fallback.count(sm.node_id) > 0;
      const bool has_prod_fb = plan.splitk_prod_fallback.count(sm.node_id) > 0;
      if (has_exp_fb && has_prod_fb) {
        throw std::runtime_error(
            "OP '" + sm.node_id +
            "' cannot carry both SPLITK_FALLBACK and SPLITK_PROD_FALLBACK");
      }
      if (!has_exp_fb && !has_prod_fb) {
        throw std::runtime_error(
            "Experimental vectorized d=32 split-K config '" + sm.config_id +
            "' requires SPLITK_FALLBACK or SPLITK_PROD_FALLBACK for '" + sm.node_id + "'");
      }
      if (has_exp_fb && !is_valid_identifier(plan.splitk_fallback.at(sm.node_id))) {
        throw std::runtime_error(
            "Invalid SPLITK_FALLBACK kernel identifier for '" + sm.node_id + "'");
      }
      if (has_prod_fb) {
        const SplitKProdFallbackSpec& pfb = plan.splitk_prod_fallback.at(sm.node_id);
        if (!is_valid_identifier(pfb.kernel_name) || pfb.min_cc < 80 || pfb.min_cc > 999 ||
            pfb.static_smem_bytes < 0 || pfb.block_x != 128u || pfb.block_y != 1u) {
          throw std::runtime_error(
              "Invalid SPLITK_PROD_FALLBACK specification for '" + sm.node_id + "'");
        }
        if (sm.bh > 0 && (pfb.grid_x != 1u || pfb.grid_y != static_cast<unsigned int>(sm.bh))) {
          throw std::runtime_error(
              "SPLITK_PROD_FALLBACK grid mismatch for '" + sm.node_id + "'");
        }
      }
    } else if (plan.splitk_fallback.count(sm.node_id)) {
      throw std::runtime_error(
          "SPLITK_FALLBACK is only valid for vectorized d=32 config, not '" +
          sm.config_id + "' on '" + sm.node_id + "'");
    } else if (plan.splitk_prod_fallback.count(sm.node_id)) {
      throw std::runtime_error(
          "SPLITK_PROD_FALLBACK is only valid for vectorized d=32 config, not '" +
          sm.config_id + "' on '" + sm.node_id + "'");
    }
    if (is_bh1_exp_cfg && sm.bh != 1) {
      throw std::runtime_error(
          "Experimental single-head split-K config '" + sm.config_id +
          "' requires bh == 1, got " + std::to_string(sm.bh));
    }
    if (is_bh1_fp32_cfg && !ok_fp32) {
      throw std::runtime_error(
          "Experimental FP32 bh=1 split-K config '" + sm.config_id +
          "' requires ('fp32', 'float32')");
    }
    if (is_bh1_fp16_cfg && !ok_fp16) {
      throw std::runtime_error(
          "Experimental FP16 bh=1 split-K config '" + sm.config_id +
          "' requires ('fp16', 'float16')");
    }
    if (is_bh1_exp_cfg) {
      const std::string expected_d = "_d" + std::to_string(sm.head_dim) + "_";
      if (sm.config_id.find(expected_d) == std::string::npos) {
        throw std::runtime_error(
            "Experimental bh=1 split-K config '" + sm.config_id +
            "' does not match head_dim=" + std::to_string(sm.head_dim));
      }
    }
    const bool base_split_ok =
        (sm.num_splits == 1 || sm.num_splits == 2 || sm.num_splits == 4 ||
         sm.num_splits == 8 || sm.num_splits == 16);
    const bool split_32_ok = (sm.num_splits == 32 && sm.bh == 1 && is_bh1_exp_cfg);
    const bool split_64_ok = (sm.num_splits == 64 && sm.bh == 1 && is_bh1_fp16_cfg);
    if (!base_split_ok && !split_32_ok && !split_64_ok) {
      throw std::runtime_error(
          "Unsupported split-K num_splits " + std::to_string(sm.num_splits) +
          " for config '" + sm.config_id + "' (bh=" + std::to_string(sm.bh) +
          ") in '" + sm.node_id + "'");
    }
    if (sm.bh < 0 || sm.bh > 65535 || sm.sk < 0 || sm.valid_k < 0 || sm.valid_k > sm.sk) {
      throw std::runtime_error("Invalid split-K shape bounds in SPLITK_META for '" + sm.node_id + "'");
    }
    if (sm.causal != 0 && sm.causal != 1) {
      throw std::runtime_error("Invalid split-K causal flag in SPLITK_META for '" + sm.node_id + "'");
    }
    if (sm.has_causal_offset != 0 && sm.has_causal_offset != 1) {
      throw std::runtime_error("Invalid split-K has_causal_offset flag for '" + sm.node_id + "'");
    }
    if (sm.has_causal_offset == 0 && sm.causal_offset != -1) {
      throw std::runtime_error(
          "SPLITK_META requires causal_offset=-1 when has_causal_offset=0 for '" + sm.node_id + "'");
    }
    if (sm.has_causal_offset == 1 && (sm.causal_offset < 0 || sm.causal_offset > 2147483647LL)) {
      throw std::runtime_error(
          "SPLITK_META causal_offset out of range [0, 2147483647] for '" + sm.node_id + "'");
    }
    const std::int64_t expected_valid_k =
        sm.causal ? std::min<std::int64_t>(sm.sk, (sm.has_causal_offset ? sm.causal_offset : 0LL) + 1LL)
                  : sm.sk;
    if (sm.valid_k != expected_valid_k) {
      throw std::runtime_error(
          "SPLITK_META valid_k mismatch for '" + sm.node_id + "'");
    }
    if (sm.static_smem_bytes < 0 || sm.min_cc < 0 || sm.min_cc > 999) {
      throw std::runtime_error(
          "Invalid device requirement in SPLITK_META for '" + sm.node_id + "'");
    }
    const std::size_t expected_scalars = sm.has_causal_offset ? 5u : 4u;
    if (op.scalar_args.size() != expected_scalars) {
      throw std::runtime_error(
          "attention_splitk OP '" + op.node_id + "' scalar count mismatch");
    }
    if (op.scalar_args[0] != sm.bh || op.scalar_args[1] != sm.sk ||
        op.scalar_args[3] != sm.num_splits ||
        (sm.has_causal_offset && op.scalar_args[4] != sm.causal_offset)) {
      throw std::runtime_error(
          "attention_splitk OP '" + op.node_id + "' scalars do not match SPLITK_META");
    }
    if (op.input_ids.size() != 3u) {
      throw std::runtime_error(
          "attention_splitk OP '" + op.node_id + "' requires exactly 3 inputs");
    }
    const std::uint64_t elem_size = ok_fp16 ? 2ull : 4ull;
    const std::uint64_t sk_d =
        static_cast<std::uint64_t>(sm.sk) * static_cast<std::uint64_t>(sm.head_dim);
    if (sm.bh > 0 && sm.sk > 0 && static_cast<std::uint64_t>(sm.bh) > 2147483647ull / sk_d) {
      throw std::runtime_error(
          "attention_splitk OP '" + op.node_id + "' exceeds int32.max KV element bound");
    }
    const std::uint64_t q_expected_bytes =
        static_cast<std::uint64_t>(sm.bh) * static_cast<std::uint64_t>(sm.head_dim) * elem_size;
    const std::uint64_t kv_expected_bytes =
        static_cast<std::uint64_t>(sm.bh) * sk_d * elem_size;
    for (std::size_t idx = 0; idx < 3u; ++idx) {
      auto vit = value_nbytes.find(op.input_ids[idx]);
      if (vit == value_nbytes.end()) {
        throw std::runtime_error(
            "attention_splitk OP '" + op.node_id + "' references unknown input '" +
            op.input_ids[idx] + "'");
      }
      const std::uint64_t expected_b = (idx == 0u) ? q_expected_bytes : kv_expected_bytes;
      if (vit->second != expected_b) {
        throw std::runtime_error(
            "attention_splitk OP '" + op.node_id + "' input '" + op.input_ids[idx] +
            "' byte size mismatch");
      }
    }
    if (buf_nbytes.at(op.out_buf_id) != q_expected_bytes) {
      throw std::runtime_error(
          "attention_splitk OP '" + op.node_id + "' output buffer byte size mismatch");
    }

    if (sm.bh == 0) {
      if (op.grid_x != 0u && op.grid_y != 0u) {
        throw std::runtime_error(
            "attention_splitk OP '" + op.node_id + "' must have zero grid when bh=0");
      }
    } else if (op.grid_x != static_cast<unsigned int>(sm.num_splits) ||
               op.grid_y != static_cast<unsigned int>(sm.bh)) {
      throw std::runtime_error(
          "attention_splitk OP '" + op.node_id + "' partial grid does not match (num_splits, bh)");
    }

    const bool use_merge = (sm.num_splits > 1 && sm.bh > 0);
    if (!use_merge) {
      if (sm.ws_id != -1 || sm.offset_po != 0 || sm.offset_pm != 0 || sm.offset_pl != 0) {
        throw std::runtime_error(
            "SPLITK_META for '" + sm.node_id + "' must not assign workspace when num_splits=1 or bh=0");
      }
      if (sm.merge_grid_x != 0u || sm.merge_block_x != 0u) {
        throw std::runtime_error(
            "SPLITK_META for '" + sm.node_id + "' must not launch merge when num_splits=1 or bh=0");
      }
    } else {
      if (ws_by_id.count(sm.ws_id) == 0) {
        throw std::runtime_error(
            "SPLITK_META for '" + sm.node_id + "' references unknown workspace id " +
            std::to_string(sm.ws_id));
      }
      if (!is_valid_identifier(sm.merge_kernel_name)) {
        throw std::runtime_error(
            "Invalid merge_kernel_name in SPLITK_META for '" + sm.node_id + "'");
      }
      if (sm.merge_grid_x != static_cast<unsigned int>(sm.bh) ||
          sm.merge_block_x != static_cast<unsigned int>(sm.head_dim)) {
        throw std::runtime_error(
            "SPLITK_META merge grid/block mismatch for '" + sm.node_id + "'");
      }
      const WorkspaceSpec& ws = *ws_by_id.at(sm.ws_id);
      const std::uint64_t pm_elems =
          static_cast<std::uint64_t>(sm.bh) * static_cast<std::uint64_t>(sm.num_splits);
      const std::uint64_t po_elems = pm_elems * static_cast<std::uint64_t>(sm.head_dim);
      const std::uint64_t total_elems = po_elems + 2ull * pm_elems;
      if (pm_elems > 2147483647ull || po_elems > 2147483647ull || total_elems > 2147483647ull) {
        throw std::runtime_error(
            "SPLITK_META workspace elements overflow int32.max for '" + sm.node_id + "'");
      }
      const std::uint64_t po_bytes = po_elems * 4ull;
      const std::uint64_t pm_bytes = pm_elems * 4ull;
      const std::uint64_t pl_bytes = pm_elems * 4ull;
      const std::uint64_t min_raw = 4ull * pm_elems * static_cast<std::uint64_t>(sm.head_dim + 2);
      if (ws.raw_bytes < min_raw || ws.aligned_bytes < min_raw) {
        throw std::runtime_error(
            "WORKSPACE " + std::to_string(ws.id) + " is smaller than required split-K bytes for '" +
            sm.node_id + "'");
      }
      if (sm.offset_po < 0 || sm.offset_pm < 0 || sm.offset_pl < 0) {
        throw std::runtime_error(
            "SPLITK_META workspace offsets must be non-negative for '" + sm.node_id + "'");
      }
      const std::uint64_t opo = static_cast<std::uint64_t>(sm.offset_po);
      const std::uint64_t opm = static_cast<std::uint64_t>(sm.offset_pm);
      const std::uint64_t opl = static_cast<std::uint64_t>(sm.offset_pl);
      if ((opo % ws.alignment_bytes) != 0 || (opm % ws.alignment_bytes) != 0 ||
          (opl % ws.alignment_bytes) != 0) {
        throw std::runtime_error(
            "SPLITK_META workspace offsets violate alignment for '" + sm.node_id + "'");
      }
      if (opo > ws.aligned_bytes || po_bytes > ws.aligned_bytes - opo ||
          opm > ws.aligned_bytes || pm_bytes > ws.aligned_bytes - opm ||
          opl > ws.aligned_bytes || pl_bytes > ws.aligned_bytes - opl) {
        throw std::runtime_error(
            "SPLITK_META workspace region exceeds workspace bounds for '" + sm.node_id + "'");
      }
      auto overlaps = [](std::uint64_t a0, std::uint64_t asz, std::uint64_t b0, std::uint64_t bsz) {
        return a0 < b0 + bsz && b0 < a0 + asz;
      };
      if (overlaps(opo, po_bytes, opm, pm_bytes) ||
          overlaps(opo, po_bytes, opl, pl_bytes) ||
          overlaps(opm, pm_bytes, opl, pl_bytes)) {
        throw std::runtime_error(
            "SPLITK_META workspace regions overlap for '" + sm.node_id + "'");
      }
    }
  }

  for (const auto& kv : plan.splitk_fallback) {
    auto oit = ops_by_id.find(kv.first);
    if (oit == ops_by_id.end()) {
      throw std::runtime_error("Orphan SPLITK_FALLBACK references unknown OP '" + kv.first + "'");
    }
    if (oit->second->kind != "attention_splitk" || plan.splitk_meta.count(kv.first) == 0) {
      throw std::runtime_error(
          "SPLITK_FALLBACK for '" + kv.first + "' requires an attention_splitk OP with SPLITK_META");
    }
    if (!is_valid_identifier(kv.second)) {
      throw std::runtime_error(
          "Invalid fallback kernel identifier in SPLITK_FALLBACK for '" + kv.first + "'");
    }
  }
  for (const auto& kv : plan.splitk_prod_fallback) {
    auto oit = ops_by_id.find(kv.first);
    if (oit == ops_by_id.end()) {
      throw std::runtime_error(
          "Orphan SPLITK_PROD_FALLBACK references unknown OP '" + kv.first + "'");
    }
    if (oit->second->kind != "attention_splitk" || plan.splitk_meta.count(kv.first) == 0) {
      throw std::runtime_error(
          "SPLITK_PROD_FALLBACK for '" + kv.first +
          "' requires an attention_splitk OP with SPLITK_META");
    }
  }

  for (const auto& op : plan.ops) {
    if (op.kind == "attention_splitk" && plan.splitk_meta.count(op.node_id) == 0) {
      throw std::runtime_error(
          "attention_splitk OP '" + op.node_id + "' is missing required SPLITK_META record");
    }
  }
}

Plan parse_plan(const std::string& plan_path) {
  std::ifstream in(plan_path);
  if (!in) {
    throw std::runtime_error("Cannot open plan file: " + plan_path);
  }
  Plan plan;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string tag;
    iss >> tag;
    if (tag == "CUDA_SOURCE") {
      iss >> plan.cuda_source_path;
    } else if (tag == "BUFFER") {
      BufferSpec b{};
      std::int64_t nbytes = -1;
      if (!(iss >> b.id >> nbytes) || nbytes < 0) {
        throw std::runtime_error("Malformed BUFFER record: " + line);
      }
      b.nbytes = static_cast<std::size_t>(nbytes);
      plan.buffers.push_back(b);
    } else if (tag == "WORKSPACE") {
      WorkspaceSpec ws{};
      std::int64_t aligned = -1;
      std::int64_t raw = -1;
      std::int64_t align = -1;
      if (!(iss >> ws.id >> ws.dtype >> aligned >> raw >> align) ||
          aligned < 0 || raw < 0 || align < 0) {
        throw std::runtime_error("Malformed WORKSPACE record: " + line);
      }
      std::string extra;
      if (iss >> extra) {
        throw std::runtime_error("Unexpected trailing token in WORKSPACE record: " + extra);
      }
      ws.aligned_bytes = static_cast<std::size_t>(aligned);
      ws.raw_bytes = static_cast<std::size_t>(raw);
      ws.alignment_bytes = static_cast<std::size_t>(align);
      plan.workspaces.push_back(std::move(ws));
    } else if (tag == "SPLITK_META") {
      SplitKMetaSpec sm{};
      std::int64_t mgx = -1;
      std::int64_t mbx = -1;
      if (!(iss >> sm.node_id >> sm.config_id >> sm.precision >> sm.io_dtype
                >> sm.num_splits >> sm.bh >> sm.sk >> sm.head_dim >> sm.valid_k
                >> sm.causal >> sm.has_causal_offset >> sm.causal_offset
                >> sm.ws_id >> sm.offset_po >> sm.offset_pm >> sm.offset_pl
                >> sm.static_smem_bytes >> sm.min_cc >> sm.target_arch
                >> sm.merge_kernel_name >> mgx >> mbx) ||
          mgx < 0 || mbx < 0 || mgx > 2147483647LL || mbx > 1024LL) {
        throw std::runtime_error("Malformed SPLITK_META record: " + line);
      }
      std::string extra;
      if (iss >> extra) {
        throw std::runtime_error("Unexpected trailing token in SPLITK_META record: " + extra);
      }
      if (plan.splitk_meta.count(sm.node_id)) {
        throw std::runtime_error("Duplicate SPLITK_META record for node '" + sm.node_id + "'");
      }
      sm.merge_grid_x = static_cast<unsigned int>(mgx);
      sm.merge_block_x = static_cast<unsigned int>(mbx);
      plan.splitk_meta[sm.node_id] = std::move(sm);
    } else if (tag == "SPLITK_FALLBACK") {
      std::string node_id;
      std::string fb_kernel;
      if (!(iss >> node_id >> fb_kernel)) {
        throw std::runtime_error("Malformed SPLITK_FALLBACK record: " + line);
      }
      std::string extra;
      if (iss >> extra) {
        throw std::runtime_error("Unexpected trailing token in SPLITK_FALLBACK record: " + extra);
      }
      if (plan.splitk_fallback.count(node_id)) {
        throw std::runtime_error("Duplicate SPLITK_FALLBACK record for node '" + node_id + "'");
      }
      plan.splitk_fallback[node_id] = std::move(fb_kernel);
    } else if (tag == "SPLITK_PROD_FALLBACK") {
      std::string node_id;
      SplitKProdFallbackSpec pfb{};
      std::int64_t gx = -1, gy = -1, bx = -1, by = -1, smem = -1, min_cc = -1;
      if (!(iss >> node_id >> pfb.kernel_name >> gx >> gy >> bx >> by >> smem >> min_cc) ||
          gx < 0 || gy < 0 || bx < 0 || by < 0 || smem < 0 || min_cc < 0 ||
          gx > 2147483647LL || gy > 65535LL || bx > 1024LL || by > 1024LL) {
        throw std::runtime_error("Malformed SPLITK_PROD_FALLBACK record: " + line);
      }
      std::string extra;
      if (iss >> extra) {
        throw std::runtime_error(
            "Unexpected trailing token in SPLITK_PROD_FALLBACK record: " + extra);
      }
      if (plan.splitk_prod_fallback.count(node_id)) {
        throw std::runtime_error(
            "Duplicate SPLITK_PROD_FALLBACK record for node '" + node_id + "'");
      }
      pfb.grid_x = static_cast<unsigned int>(gx);
      pfb.grid_y = static_cast<unsigned int>(gy);
      pfb.block_x = static_cast<unsigned int>(bx);
      pfb.block_y = static_cast<unsigned int>(by);
      pfb.static_smem_bytes = static_cast<int>(smem);
      pfb.min_cc = static_cast<int>(min_cc);
      plan.splitk_prod_fallback[node_id] = std::move(pfb);
    } else if (tag == "CONSTANT") {
      TensorBlobSpec c{};
      std::int64_t nbytes = -1;
      if (!(iss >> c.name >> nbytes >> c.path) || nbytes < 0) {
        throw std::runtime_error("Malformed CONSTANT record: " + line);
      }
      c.nbytes = static_cast<std::size_t>(nbytes);
      plan.constants.push_back(std::move(c));
    } else if (tag == "INPUT") {
      TensorBlobSpec inp{};
      std::int64_t nbytes = -1;
      if (!(iss >> inp.name >> nbytes >> inp.path) || nbytes < 0) {
        throw std::runtime_error("Malformed INPUT record: " + line);
      }
      inp.nbytes = static_cast<std::size_t>(nbytes);
      plan.inputs.push_back(std::move(inp));
    } else if (tag == "META") {
      OpMetaSpec m{};
      if (!(iss >> m.node_id >> m.config_id >> m.precision >> m.io_dtype
                >> m.static_smem_bytes >> m.dynamic_smem_bytes >> m.min_cc >> m.target_arch)) {
        throw std::runtime_error("Malformed META record: " + line);
      }
      std::string extra;
      if (iss >> extra) {
        throw std::runtime_error("Unexpected trailing token in META record: " + extra);
      }
      if (plan.op_meta.count(m.node_id)) {
        throw std::runtime_error("Duplicate META record for node '" + m.node_id + "'");
      }
      plan.op_meta[m.node_id] = std::move(m);
    } else if (tag == "OP") {
      OpSpec op{};
      std::int64_t gx = -1, gy = -1, bx = -1, by = -1;
      std::size_t num_scalars = 0;
      std::size_t num_inputs = 0;
      if (!(iss >> op.node_id >> op.kind >> op.kernel_name
                >> gx >> gy >> bx >> by
                >> op.out_buf_id >> num_scalars >> num_inputs) ||
          gx < 0 || gy < 0 || bx < 0 || by < 0 ||
          gx > 2147483647LL || gy > 65535LL || bx > 1024LL || by > 1024LL) {
        throw std::runtime_error("Malformed or out-of-range OP record: " + line);
      }
      op.grid_x = static_cast<unsigned int>(gx);
      op.grid_y = static_cast<unsigned int>(gy);
      op.block_x = static_cast<unsigned int>(bx);
      op.block_y = static_cast<unsigned int>(by);
      op.scalar_args.resize(num_scalars);
      for (std::size_t i = 0; i < num_scalars; ++i) {
        std::int64_t val = 0;
        if (!(iss >> val) || val < -2147483648LL || val > 2147483647LL) {
          throw std::runtime_error("Malformed or out-of-range OP scalar arg in: " + line);
        }
        op.scalar_args[i] = static_cast<int>(val);
      }
      op.input_ids.resize(num_inputs);
      for (std::size_t i = 0; i < num_inputs; ++i) {
        if (!(iss >> op.input_ids[i])) {
          throw std::runtime_error("Malformed OP input id in: " + line);
        }
      }
      plan.ops.push_back(std::move(op));
    } else if (tag == "OUTPUT") {
      OutputSpec o{};
      std::int64_t nbytes = -1;
      if (!(iss >> o.name >> o.buf_id >> nbytes >> o.path) || nbytes < 0) {
        throw std::runtime_error("Malformed OUTPUT record: " + line);
      }
      o.nbytes = static_cast<std::size_t>(nbytes);
      plan.outputs.push_back(std::move(o));
    } else {
      throw std::runtime_error("Unknown plan directive: " + tag);
    }
  }
  validate_plan_structure(plan);
  return plan;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::cerr << "Usage: deepcore_runner <plan.dplan> [--nvrtc <path>] "
                   "[--cuda-include <dir>] [--warmup N] [--repeat N]\n";
      return 2;
    }
    std::string plan_path = argv[1];
    std::string nvrtc_hint;
    std::string cuda_include;
    int warmup = 10;
    int repeat = 50;
    for (int i = 2; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--nvrtc" && i + 1 < argc) {
        nvrtc_hint = argv[++i];
      } else if (arg == "--cuda-include" && i + 1 < argc) {
        cuda_include = argv[++i];
      } else if (arg == "--warmup" && i + 1 < argc) {
        warmup = std::stoi(argv[++i]);
      } else if (arg == "--repeat" && i + 1 < argc) {
        repeat = std::stoi(argv[++i]);
      } else {
        throw std::runtime_error("Unknown or incomplete argument: " + arg);
      }
    }

    Plan plan = parse_plan(plan_path);
    CudaApi api;
    api.init(nvrtc_hint);

    check_cu(api.cuInit(0), "cuInit");
    CUdevice device = 0;
    check_cu(api.cuDeviceGet(&device, 0), "cuDeviceGet");
    char device_name[256] = {};
    check_cu(api.cuDeviceGetName(device_name, sizeof(device_name), device), "cuDeviceGetName");
    CUcontext ctx = nullptr;
    check_cu(api.cuDevicePrimaryCtxRetain(&ctx, device), "cuDevicePrimaryCtxRetain");
    check_cu(api.cuCtxSetCurrent(ctx), "cuCtxSetCurrent");

    std::string source = read_text_file(plan.cuda_source_path);
    nvrtcProgram prog = nullptr;
    check_nvrtc(
        api,
        api.nvrtcCreateProgram(&prog, source.c_str(), "deepcore.cu", 0, nullptr, nullptr),
        "nvrtcCreateProgram");

    int cc_major = 0;
    int cc_minor = 0;
    int max_static_smem = 49152;
    check_cu(
        api.cuDeviceGetAttribute(&cc_major, 75, device),
        "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)");
    check_cu(
        api.cuDeviceGetAttribute(&cc_minor, 76, device),
        "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)");
    check_cu(
        api.cuDeviceGetAttribute(&max_static_smem, 8, device),
        "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK)");
    const int device_cc = cc_major * 10 + cc_minor;

    bool needs_sm80 = (source.find("mma.sync.") != std::string::npos);
    for (const auto& op : plan.ops) {
      if (op.grid_y > 65535u) {
        throw std::runtime_error(
            "Op '" + op.node_id + "' grid_y (" + std::to_string(op.grid_y) +
            ") exceeds CUDA limit 65535");
      }
      auto it = plan.op_meta.find(op.node_id);
      if (it != plan.op_meta.end()) {
        const OpMetaSpec& m = it->second;
        if (device_cc < m.min_cc) {
          throw std::runtime_error(
              "Kernel config '" + m.config_id + "' (" + m.precision + ") requires CC >= " +
              std::to_string(m.min_cc) + ", got " + std::to_string(device_cc));
        }
        if (m.dynamic_smem_bytes != 0) {
          throw std::runtime_error(
              "Kernel config '" + m.config_id + "' requires dynamic SMEM (" +
              std::to_string(m.dynamic_smem_bytes) + " B), which is disabled in this static-SMEM runner");
        }
        if (m.static_smem_bytes > max_static_smem) {
          throw std::runtime_error(
              "Kernel config '" + m.config_id + "' requires " +
              std::to_string(m.static_smem_bytes) + " B static SMEM, exceeding device limit " +
              std::to_string(max_static_smem) + " B");
        }
        if (m.min_cc >= 80) {
          needs_sm80 = true;
        }
      }
      auto sit = plan.splitk_meta.find(op.node_id);
      if (sit != plan.splitk_meta.end()) {
        const SplitKMetaSpec& sm = sit->second;
        if (device_cc < sm.min_cc) {
          throw std::runtime_error(
              "Split-K config '" + sm.config_id + "' (" + sm.precision + ") requires CC >= " +
              std::to_string(sm.min_cc) + ", got " + std::to_string(device_cc));
        }
        if (sm.static_smem_bytes > max_static_smem) {
          throw std::runtime_error(
              "Split-K config '" + sm.config_id + "' requires " +
              std::to_string(sm.static_smem_bytes) + " B static SMEM, exceeding device limit " +
              std::to_string(max_static_smem) + " B");
        }
      }
      auto pfbit = plan.splitk_prod_fallback.find(op.node_id);
      if (pfbit != plan.splitk_prod_fallback.end()) {
        const SplitKProdFallbackSpec& pfb = pfbit->second;
        if (device_cc < pfb.min_cc) {
          throw std::runtime_error(
              "SPLITK_PROD_FALLBACK '" + pfb.kernel_name + "' requires CC >= " +
              std::to_string(pfb.min_cc) + ", got " + std::to_string(device_cc));
        }
        if (pfb.static_smem_bytes > max_static_smem) {
          throw std::runtime_error(
              "SPLITK_PROD_FALLBACK '" + pfb.kernel_name + "' requires " +
              std::to_string(pfb.static_smem_bytes) + " B static SMEM, exceeding limit " +
              std::to_string(max_static_smem) + " B");
        }
        if (pfb.min_cc >= 80) {
          needs_sm80 = true;
        }
      }
    }

    std::vector<const char*> compile_opts = {"--std=c++11"};
    if (needs_sm80) {
      if (cc_major < 8) {
        throw std::runtime_error(
            "CUDA Tensor Core attention kernels require Compute Capability >= 8.0");
      }
      compile_opts.push_back("--gpu-architecture=compute_80");
    }
    std::string include_flag;
    if (!cuda_include.empty()) {
      include_flag = "-I" + cuda_include;
      compile_opts.push_back(include_flag.c_str());
    }
    nvrtcResult compile_res =
        api.nvrtcCompileProgram(prog, static_cast<int>(compile_opts.size()), compile_opts.data());
    std::size_t log_size = 0;
    api.nvrtcGetProgramLogSize(prog, &log_size);
    if (log_size > 1) {
      std::string log(log_size, '\0');
      api.nvrtcGetProgramLog(prog, log.data());
      if (compile_res != NVRTC_SUCCESS_CODE) {
        std::cerr << log << "\n";
      }
    }
    check_nvrtc(api, compile_res, "nvrtcCompileProgram");

    std::size_t ptx_size = 0;
    check_nvrtc(api, api.nvrtcGetPTXSize(prog, &ptx_size), "nvrtcGetPTXSize");
    std::string ptx(ptx_size, '\0');
    check_nvrtc(api, api.nvrtcGetPTX(prog, ptx.data()), "nvrtcGetPTX");
    api.nvrtcDestroyProgram(&prog);

    CUmodule module = nullptr;
    check_cu(api.cuModuleLoadData(&module, ptx.data()), "cuModuleLoadData");

    std::unordered_map<std::string, CUfunction> functions;
    for (const auto& op : plan.ops) {
      if (functions.find(op.kernel_name) == functions.end()) {
        CUfunction fn = nullptr;
        check_cu(api.cuModuleGetFunction(&fn, module, op.kernel_name.c_str()), "cuModuleGetFunction");
        functions[op.kernel_name] = fn;
      }
      auto sit = plan.splitk_meta.find(op.node_id);
      if (sit != plan.splitk_meta.end() && sit->second.num_splits > 1 && sit->second.bh > 0) {
        const std::string& mname = sit->second.merge_kernel_name;
        if (functions.find(mname) == functions.end()) {
          CUfunction mfn = nullptr;
          check_cu(api.cuModuleGetFunction(&mfn, module, mname.c_str()), "cuModuleGetFunction(merge)");
          functions[mname] = mfn;
        }
      }
      auto fbit = plan.splitk_fallback.find(op.node_id);
      if (fbit != plan.splitk_fallback.end()) {
        const std::string& fbname = fbit->second;
        if (functions.find(fbname) == functions.end()) {
          CUfunction fbfn = nullptr;
          check_cu(api.cuModuleGetFunction(&fbfn, module, fbname.c_str()), "cuModuleGetFunction(fallback)");
          functions[fbname] = fbfn;
        }
      }
      auto pfbit = plan.splitk_prod_fallback.find(op.node_id);
      if (pfbit != plan.splitk_prod_fallback.end()) {
        const std::string& fbname = pfbit->second.kernel_name;
        if (functions.find(fbname) == functions.end()) {
          CUfunction fbfn = nullptr;
          check_cu(api.cuModuleGetFunction(&fbfn, module, fbname.c_str()), "cuModuleGetFunction(prod_fallback)");
          functions[fbname] = fbfn;
        }
      }
    }

    std::unordered_map<int, CUdeviceptr> pool_buffers;
    for (const auto& b : plan.buffers) {
      CUdeviceptr ptr = 0;
      if (b.nbytes > 0) {
        check_cu(api.cuMemAlloc(&ptr, b.nbytes), "cuMemAlloc(pool)");
      }
      pool_buffers[b.id] = ptr;
    }

    std::unordered_map<int, CUdeviceptr> workspace_ptrs;
    std::size_t total_workspace_bytes = 0;
    std::size_t allocated_workspaces = 0;
    for (const auto& ws : plan.workspaces) {
      CUdeviceptr ptr = 0;
      if (ws.aligned_bytes > 0) {
        check_cu(api.cuMemAlloc(&ptr, ws.aligned_bytes), "cuMemAlloc(workspace)");
        if ((ptr % ws.alignment_bytes) != 0) {
          throw std::runtime_error(
              "cuMemAlloc(workspace) returned misaligned pointer for workspace " +
              std::to_string(ws.id));
        }
        total_workspace_bytes += ws.aligned_bytes;
        allocated_workspaces += 1;
      }
      workspace_ptrs[ws.id] = ptr;
    }

    std::unordered_map<std::string, CUdeviceptr> value_ptrs;
    std::vector<CUdeviceptr> pinned_allocs;
    auto stage_blob = [&](const TensorBlobSpec& blob) {
      std::vector<char> host = read_binary_file(blob.path);
      CUdeviceptr ptr = 0;
      if (blob.nbytes > 0) {
        check_cu(api.cuMemAlloc(&ptr, blob.nbytes), "cuMemAlloc(blob)");
        check_cu(api.cuMemcpyHtoD(ptr, host.data(), blob.nbytes), "cuMemcpyHtoD");
      }
      pinned_allocs.push_back(ptr);
      value_ptrs[blob.name] = ptr;
    };

    for (const auto& c : plan.constants) stage_blob(c);
    for (const auto& inp : plan.inputs) stage_blob(inp);
    for (const auto& op : plan.ops) {
      value_ptrs[op.node_id] = pool_buffers.at(op.out_buf_id);
    }

    auto execute_once = [&]() {
      for (const auto& op : plan.ops) {
        if (op.grid_x == 0 || op.grid_y == 0) {
          continue;
        }
        if (op.kind == "attention_splitk") {
          const SplitKMetaSpec& sm = plan.splitk_meta.at(op.node_id);
          CUfunction fn = functions.at(op.kernel_name);
          CUdeviceptr po_ptr = 0;
          CUdeviceptr pm_ptr = 0;
          CUdeviceptr pl_ptr = 0;
          const bool use_merge = (sm.num_splits > 1 && sm.bh > 0);
          if (use_merge) {
            const CUdeviceptr ws_base = workspace_ptrs.at(sm.ws_id);
            po_ptr = ws_base + static_cast<CUdeviceptr>(sm.offset_po);
            pm_ptr = ws_base + static_cast<CUdeviceptr>(sm.offset_pm);
            pl_ptr = ws_base + static_cast<CUdeviceptr>(sm.offset_pl);
          }
          CUdeviceptr out_ptr = pool_buffers.at(op.out_buf_id);
          std::vector<CUdeviceptr> ptrs;
          ptrs.reserve(7);
          for (const auto& in_id : op.input_ids) {
            ptrs.push_back(value_ptrs.at(in_id));
          }
          ptrs.push_back(out_ptr);
          ptrs.push_back(po_ptr);
          ptrs.push_back(pm_ptr);
          ptrs.push_back(pl_ptr);
          std::vector<int> scalars = op.scalar_args;
          std::vector<void*> params;
          params.reserve(ptrs.size() + scalars.size());
          for (auto& p : ptrs) params.push_back(&p);
          for (auto& s : scalars) params.push_back(&s);
          auto pfbit = plan.splitk_prod_fallback.find(op.node_id);
          if (pfbit != plan.splitk_prod_fallback.end() && sm.bh > 0 && sm.sk > 0) {
            const bool aligned_u2 = (((ptrs[0] | ptrs[1] | ptrs[2]) & 7ull) == 0ull);
            if (!aligned_u2) {
              const SplitKProdFallbackSpec& pfb = pfbit->second;
              CUfunction pffn = functions.at(pfb.kernel_name);
              int fb_bh = static_cast<int>(sm.bh);
              int fb_sq = 1;
              int fb_sk = static_cast<int>(sm.sk);
              int fb_scale_bits = op.scalar_args[2];
              int fb_offset = static_cast<int>(sm.causal_offset);
              std::vector<void*> fb_params = {
                  &ptrs[0], &ptrs[1], &ptrs[2], &out_ptr,
                  &fb_bh, &fb_sq, &fb_sk, &fb_scale_bits};
              if (sm.has_causal_offset) {
                fb_params.push_back(&fb_offset);
              }
              check_cu(
                  api.cuLaunchKernel(
                      pffn, pfb.grid_x, pfb.grid_y, 1, pfb.block_x, pfb.block_y, 1,
                      0, nullptr, fb_params.data(), nullptr),
                  "cuLaunchKernel(splitk_prod_fallback)");
              continue;
            }
          }
          auto fbit = plan.splitk_fallback.find(op.node_id);
          if (fbit != plan.splitk_fallback.end() && sm.bh > 0) {
            const bool aligned_u2 = (((ptrs[0] | ptrs[1] | ptrs[2]) & 7ull) == 0ull);
            if (!aligned_u2) {
              fn = functions.at(fbit->second);
            }
          }
          check_cu(
              api.cuLaunchKernel(
                  fn, op.grid_x, op.grid_y, 1, op.block_x, op.block_y, 1,
                  0, nullptr, params.data(), nullptr),
              "cuLaunchKernel(splitk)");
          if (use_merge) {
            CUfunction mfn = functions.at(sm.merge_kernel_name);
            int m_bh = static_cast<int>(sm.bh);
            int m_splits = sm.num_splits;
            void* mparams[] = {&po_ptr, &pm_ptr, &pl_ptr, &out_ptr, &m_bh, &m_splits};
            check_cu(
                api.cuLaunchKernel(
                    mfn, sm.merge_grid_x, 1, 1, sm.merge_block_x, 1, 1,
                    0, nullptr, mparams, nullptr),
                "cuLaunchKernel(splitk_merge)");
          }
          continue;
        }
        CUfunction fn = functions.at(op.kernel_name);
        std::vector<CUdeviceptr> ptrs;
        ptrs.reserve(op.input_ids.size() + 1);
        for (const auto& in_id : op.input_ids) {
          ptrs.push_back(value_ptrs.at(in_id));
        }
        ptrs.push_back(pool_buffers.at(op.out_buf_id));
        std::vector<int> scalars = op.scalar_args;
        std::vector<void*> params;
        params.reserve(ptrs.size() + scalars.size());
        for (auto& p : ptrs) params.push_back(&p);
        for (auto& s : scalars) params.push_back(&s);
        check_cu(
            api.cuLaunchKernel(
                fn, op.grid_x, op.grid_y, 1, op.block_x, op.block_y, 1,
                0, nullptr, params.data(), nullptr),
            "cuLaunchKernel");
      }
    };

    for (int i = 0; i < warmup; ++i) {
      execute_once();
    }
    check_cu(api.cuCtxSynchronize(), "cuCtxSynchronize(warmup)");

    CUevent ev_start = nullptr;
    CUevent ev_stop = nullptr;
    check_cu(api.cuEventCreate(&ev_start, 0), "cuEventCreate(start)");
    check_cu(api.cuEventCreate(&ev_stop, 0), "cuEventCreate(stop)");

    std::vector<float> samples_ms;
    samples_ms.reserve(static_cast<std::size_t>(std::max(1, repeat)));
    int timed_runs = std::max(1, repeat);
    for (int i = 0; i < timed_runs; ++i) {
      check_cu(api.cuEventRecord(ev_start, nullptr), "cuEventRecord(start)");
      execute_once();
      check_cu(api.cuEventRecord(ev_stop, nullptr), "cuEventRecord(stop)");
      check_cu(api.cuEventSynchronize(ev_stop), "cuEventSynchronize");
      float elapsed = 0.0f;
      check_cu(api.cuEventElapsedTime(&elapsed, ev_start, ev_stop), "cuEventElapsedTime");
      samples_ms.push_back(elapsed);
    }

    for (const auto& out_spec : plan.outputs) {
      std::vector<char> host(out_spec.nbytes);
      if (out_spec.nbytes > 0) {
        check_cu(
            api.cuMemcpyDtoH(host.data(), pool_buffers.at(out_spec.buf_id), out_spec.nbytes),
            "cuMemcpyDtoH");
      }
      write_binary_file(out_spec.path, host);
    }

    std::sort(samples_ms.begin(), samples_ms.end());
    double median_ms = samples_ms[samples_ms.size() / 2];
    if (samples_ms.size() % 2 == 0) {
      median_ms = 0.5 * (samples_ms[samples_ms.size() / 2 - 1] + samples_ms[samples_ms.size() / 2]);
    }

    std::cout << "device=" << device_name << "\n";
    std::cout << "buffers_allocated=" << plan.buffers.size() << "\n";
    std::cout << "workspaces_allocated=" << allocated_workspaces << "\n";
    std::cout << "workspace_bytes=" << total_workspace_bytes << "\n";
    std::cout << "ops_executed=" << plan.ops.size() << "\n";
    std::cout << std::fixed << std::setprecision(6)
              << "cpp_cuda_events_median_ms=" << median_ms << "\n";

    api.cuEventDestroy(ev_start);
    api.cuEventDestroy(ev_stop);
    for (auto ptr : pinned_allocs) {
      if (ptr) api.cuMemFree(ptr);
    }
    for (const auto& kv : workspace_ptrs) {
      if (kv.second) api.cuMemFree(kv.second);
    }
    for (const auto& kv : pool_buffers) {
      if (kv.second) api.cuMemFree(kv.second);
    }
    api.cuModuleUnload(module);
    api.cuDevicePrimaryCtxRelease(device);
    return 0;
  } catch (const std::exception& err) {
    std::cerr << "deepcore_runner error: " << err.what() << "\n";
    return 1;
  }
}
