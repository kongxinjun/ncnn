// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// hunt: test-only harness for sweeping ncnn layers against the naive reference.
// Nothing here is part of the ncnn library; see hunt/README.md.

#ifndef HUNT_H
#define HUNT_H

#include "layer.h"
#include "mat.h"
#include "option.h"
#include "paramdict.h"

#include <map>
#include <string>
#include <vector>

namespace hunt {

// ------------------------------------------------------------ expressions
// tiny expression language used by sweep specs: numbers, $var or var, + - * / %,
// comparisons, && || !, ?:, min() max() abs() ceil() floor()
typedef std::map<std::string, double> Vars;
double eval_expr(const std::string& expr, const Vars& vars, bool* ok = 0);

// ------------------------------------------------------------ specs
struct InputSpec
{
    std::vector<std::string> shape; // 1..4 expressions, w h [d] c order
    std::string lo, hi;             // value range expressions
    int kind;                       // 0 float, 1 integer values (stored as float), 2 int8 (s8 mat)
};

struct Spec
{
    std::string name;
    std::string type;
    std::string param;                       // "0=$cout 1=$k ..." with expressions
    std::vector<InputSpec> inputs;           // one per bottom blob
    std::vector<std::pair<std::string, std::vector<std::string> > > grid; // ordered axes
    std::string when;                        // filter expression (optional)
    int sample;                              // max cases after filtering (0 = all)
    int outs;                                // top blob count
    std::map<int, std::string> wgen;         // per weight-load-index generator override
    std::string cpu;                         // config list override
    std::string gpu;
    std::map<std::string, double> tol;       // dtype -> tolerance override
    int flags;                               // HUNT_SPEC_* bits
};

enum
{
    HUNT_SPEC_NO_GPU = 1,
    HUNT_SPEC_NO_CPU = 2,
    HUNT_SPEC_NONDET_OK = 4, // outputs whose element order is unspecified (never set by default)
};

int load_specs(const char* path, std::vector<Spec>& specs);

struct Case
{
    const Spec* spec;
    Vars vars;
    std::string id;       // spec:var=value,...
    std::string param;    // expanded param text
    std::vector<std::vector<int> > shapes;
    std::vector<float> lo, hi;
};

void expand_cases(const Spec& spec, std::vector<Case>& cases, unsigned int seed);

// ------------------------------------------------------------ configs
struct Config
{
    std::string name;
    bool gpu;
    ncnn::Option opt;
    int threads;
    bool any_packing; // feed pack1 (cpu) / pack1 (gpu any packing) input instead of the optimal packing
    bool shape_hint;  // set bottom_shapes/top_shapes before create_pipeline
    int dtype;        // 0 fp32, 1 fp16 storage, 2 fp16 arithmetic, 3 bf16, 4 int8
};

// name: base[-mod...]; bases c32 c32p0 c16s c16sa cbf16 cbf16p0 g32 g16p g16s g16sa gbf16
// mods: t<N> any hint wino0 w23off w43off w63off sgemm0 cm0 sg0 shm0 light0 i80 a55
bool parse_config(const std::string& name, Config& cfg);
std::vector<std::string> split(const std::string& s, char sep);

// ------------------------------------------------------------ running layers
struct LayerData
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights;
    std::vector<int> weight_types; // ModelBin load type of each weight (0 tagged, 1 raw float, 4/6/8 raw bytes)
    std::vector<ncnn::Mat> inputs;
    std::vector<int> input_kinds; // InputSpec::kind; integer inputs are never rounded
    int ntop;
    std::vector<ncnn::Mat> top_shapes_hint; // reference output shapes, for -hint configs
};

// load params, generate weights by recording what the naive layer loads, generate inputs
int prepare_case(const Case& c, LayerData& d, unsigned int seed, std::string& err);

// naive reference in fp32 (inputs and float weights optionally rounded to fp16 (1) or bf16 (2) first)
int run_naive(const std::string& type, const LayerData& d, int round_mode, std::vector<ncnn::Mat>& out, std::string& err);
// returns 233 when the layer does not support the config
int run_cpu(const std::string& type, const LayerData& d, const Config& cfg, std::vector<ncnn::Mat>& out, std::string& impl, std::string& err);
#if NCNN_VULKAN
int run_gpu(const std::string& type, const LayerData& d, const Config& cfg, int device, std::vector<ncnn::Mat>& out, std::string& err);
int pick_gpu(const std::string& want, std::string& desc); // want: index, "nvidia", "any"

// run_gpu times the layer when iters > 0 (layersweep --time): forward recorded iters times
// between two timestamps, reps submits after one warmup, median gpu / wall time per forward in us
struct GpuTiming
{
    int iters;
    int reps;
    double gpu_us;
    double wall_us;
    int top_elempack;
    double gpu_min_us;
    double gpu_max_us;
};
extern GpuTiming g_gpu_timing;
#endif

// ------------------------------------------------------------ comparing
struct Stats
{
    double max_abs;   // max |out - ref|
    double ref_max;   // max |ref|
    double nerr;      // max_abs / max(ref_max, 1e-30)
    double max_rel;   // max |out-ref| / (|ref| + ref_max * 1e-3)
    double max_ulp;   // in units of the tested storage type at the reference value
    double p99_ulp;
    long nonfinite;   // out not finite while ref finite
    long count;
    bool shape_ok;
    std::string shape_msg;
};

// scale_floor: lower bound of the normalizer, so all-tiny references (swish(-100)) do not turn
// rounding noise into relative errors of 1; layersweep passes 1e-3 * max |input|
Stats compare(const std::vector<ncnn::Mat>& out, const std::vector<ncnn::Mat>& ref, int dtype, double scale_floor = 0);
double default_tol(int dtype);

std::string mat_shape_str(const ncnn::Mat& m);

} // namespace hunt

#endif // HUNT_H
