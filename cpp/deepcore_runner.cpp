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
  std::vector<OpSpec> ops;
  std::vector<OutputSpec> outputs;
};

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
      iss >> b.id >> b.nbytes;
      plan.buffers.push_back(b);
    } else if (tag == "CONSTANT") {
      TensorBlobSpec c{};
      iss >> c.name >> c.nbytes >> c.path;
      plan.constants.push_back(std::move(c));
    } else if (tag == "INPUT") {
      TensorBlobSpec inp{};
      iss >> inp.name >> inp.nbytes >> inp.path;
      plan.inputs.push_back(std::move(inp));
    } else if (tag == "OP") {
      OpSpec op{};
      std::size_t num_scalars = 0;
      std::size_t num_inputs = 0;
      iss >> op.node_id >> op.kind >> op.kernel_name
          >> op.grid_x >> op.grid_y >> op.block_x >> op.block_y
          >> op.out_buf_id >> num_scalars >> num_inputs;
      op.scalar_args.resize(num_scalars);
      for (std::size_t i = 0; i < num_scalars; ++i) {
        iss >> op.scalar_args[i];
      }
      op.input_ids.resize(num_inputs);
      for (std::size_t i = 0; i < num_inputs; ++i) {
        iss >> op.input_ids[i];
      }
      plan.ops.push_back(std::move(op));
    } else if (tag == "OUTPUT") {
      OutputSpec o{};
      iss >> o.name >> o.buf_id >> o.nbytes >> o.path;
      plan.outputs.push_back(std::move(o));
    } else {
      throw std::runtime_error("Unknown plan directive: " + tag);
    }
  }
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

    std::vector<const char*> compile_opts = {"--std=c++11"};
    if (source.find("mma.sync.") != std::string::npos) {
      int cc_major = 0;
      check_cu(
          api.cuDeviceGetAttribute(&cc_major, 75, device),
          "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)");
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
