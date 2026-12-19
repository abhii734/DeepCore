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

struct OutputSpec {
  std::string name;
  int buf_id;
  std::size_t nbytes;
  std::string path;
};

struct Plan {
  std::string cuda_source_path;
  std::vector<BufferSpec> buffers;
  std::vector<TensorBlobSpec> constants;
  std::vector<TensorBlobSpec> inputs;
  std::unordered_map<std::string, OpMetaSpec> op_meta;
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
      if (op.scalar_args.size() != 4) {
        throw std::runtime_error("Attention OP '" + op.node_id + "' requires 4 scalar arguments");
      }
      const std::int64_t bh = op.scalar_args[0];
      const std::int64_t sq = op.scalar_args[1];
      const std::int64_t sk = op.scalar_args[2];
      if (bh < 0 || sq < 0 || sk < 0) {
        throw std::runtime_error(
            "Attention OP '" + op.node_id + "' has negative dimension argument");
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
        if (!(iss >> op.scalar_args[i])) {
          throw std::runtime_error("Malformed OP scalar arg in: " + line);
        }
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
    }

    std::unordered_map<int, CUdeviceptr> pool_buffers;
    for (const auto& b : plan.buffers) {
      CUdeviceptr ptr = 0;
      if (b.nbytes > 0) {
        check_cu(api.cuMemAlloc(&ptr, b.nbytes), "cuMemAlloc(pool)");
      }
      pool_buffers[b.id] = ptr;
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
    std::cout << "ops_executed=" << plan.ops.size() << "\n";
    std::cout << std::fixed << std::setprecision(6)
              << "cpp_cuda_events_median_ms=" << median_ms << "\n";

    api.cuEventDestroy(ev_start);
    api.cuEventDestroy(ev_stop);
    for (auto ptr : pinned_allocs) {
      if (ptr) api.cuMemFree(ptr);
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
