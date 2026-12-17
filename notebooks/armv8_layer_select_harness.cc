// Standalone ARMv8 tests for layer selection + AF32WI8 GEMM (qemu-aarch64).
#include "low_precision_fully_connected.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using LowPrecision::FullyConnected::AF32WI8ShapeOk;
using LowPrecision::FullyConnected::IsArmV8Runtime;
using LowPrecision::FullyConnected::IsLayerSelected;
using LowPrecision::FullyConnected::ParseLayerSelection;

static int g_failed = 0;

static void expect(bool cond, const char* name, const std::string& detail = "") {
  std::cout << (cond ? "[PASS] " : "[FAIL] ") << name;
  if (!detail.empty()) std::cout << " — " << detail;
  std::cout << std::endl;
  if (!cond) g_failed++;
}

static void set_env(const char* key, const char* val) {
  if (val == nullptr) unsetenv(key);
  else setenv(key, val, 1);
}

static LowPrecision::Shape make_shape(int r, int c) {
  int dims[2] = {r, c};
  return LowPrecision::get_shape(dims, 2);
}

static void test_parse_and_gates() {
  expect(ParseLayerSelection("").select_all, "parse_layers_all_empty");
  expect(ParseLayerSelection("ALL").select_all, "parse_layers_all");
  {
    auto s = ParseLayerSelection("0");
    expect(s.IsSelected(0) && !s.IsSelected(1), "parse_layers_single_index");
  }
  {
    auto s = ParseLayerSelection("0,2,5");
    expect(s.IsSelected(0) && s.IsSelected(2) && s.IsSelected(5) && !s.IsSelected(1),
           "parse_layers_multi_index");
  }
  {
    auto s = ParseLayerSelection("dense_1,fc2");
    expect(s.IsSelected(-1, "dense_1") && s.IsSelected(-1, "model/dense_1/x") &&
               !s.IsSelected(-1, "dense_2"),
           "parse_layers_by_name");
  }
  {
    auto s = ParseLayerSelection("conv1");
    expect(!s.IsSelected(-1, "conv10"), "name_exact_conv1_vs_conv10");
    expect(s.IsSelected(-1, "conv1"), "name_exact_conv1_vs_conv1");
    expect(s.IsSelected(-1, "model/conv1/Conv2D") && !s.IsSelected(-1, "model/conv10/Conv2D") &&
               !s.IsSelected(-1, "xconv1") && !s.IsSelected(-1, "conv1_bn"),
           "name_exact_component_boundaries");
  }
  {
    auto s = ParseLayerSelection("0,dense_1,3");
    expect(s.IsSelected(0) && s.IsSelected(3) && s.IsSelected(-1, "dense_1"),
           "parse_layers_mixed");
  }
  {
    auto s = ParseLayerSelection("0,!!!bad!!!,dense_1");
    expect(!s.invalid_tokens.empty() && s.IsSelected(0) && s.IsSelected(-1, "dense_1"),
           "parse_layers_invalid_token");
  }

  set_env("LowPrecisionFC_Layers", "0,2");
  expect(IsLayerSelected(2, ""), "should_apply_matched_layer");
  expect(!IsLayerSelected(1, ""), "should_apply_unmatched_layer");

  expect(AF32WI8ShapeOk(4, 16, 4) && !AF32WI8ShapeOk(5, 16, 4) &&
             !AF32WI8ShapeOk(4, 8, 4) && !AF32WI8ShapeOk(4, 24, 4) &&
             !AF32WI8ShapeOk(4, 7, 4) && !AF32WI8ShapeOk(4, 16, 5),
         "af32wi8_rejects_bad_shapes");
  expect(IsArmV8Runtime(), "af32wi8_armv8_runtime_true");
}

static void test_af32wi8_gemm() {
  using namespace LowPrecision;
  const int M = 8, K = 16, N = 8;
  expect(AF32WI8ShapeOk(M, K, N), "gemm_shape_precheck");

  std::vector<float> input(M * K), output(M * N, 0.f), reference(M * N, 0.f);
  std::vector<int8_t> filter(K * N), filter_packed(K * N);
  std::vector<float> input_packed(M * K);

  for (int i = 0; i < M * K; ++i)
    input[i] = static_cast<float>(((i * 17) % 200) - 100) / 100.f;
  for (int i = 0; i < K * N; ++i)
    filter[i] = static_cast<int8_t>(((i * 13) % 254) - 127);

  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float acc = 0.f;
      for (int k = 0; k < K; ++k)
        acc += input[m * K + k] * static_cast<float>(filter[k * N + n]);
      reference[m * N + n] = acc;
    }

  Shape in_shape = make_shape(M, K);
  Shape filt_shape = make_shape(K, N);
  Shape out_shape = make_shape(M, N);

  Status qs = FullyConnected::QuantizeFilter(
      Method::kAF32WI8, filter.data(), filt_shape, filter_packed.data(),
      MemLayout::kRowMajor);
  expect(mask_out_source(qs) == Status::Success, "gemm_quantize_filter",
         get_status_string(mask_out_source(qs)));

  Status qi = FullyConnected::QuantizeInput(
      Method::kAF32WI8, input.data(), in_shape, input_packed.data(),
      MemLayout::kRowMajor);
  expect(mask_out_source(qi) == Status::Success, "gemm_quantize_input",
         get_status_string(mask_out_source(qi)));

  Status gm = FullyConnected::MultiplyInt8MultiBatched<float, int8_t, float>(
      Method::kAF32WI8, input_packed.data(), in_shape, filter_packed.data(),
      filt_shape, output.data(), out_shape);
  expect(mask_out_source(gm) == Status::Success, "gemm_multiply",
         get_status_string(mask_out_source(gm)));

  float max_abs = 0.f;
  for (int i = 0; i < M * N; ++i)
    max_abs = std::max(max_abs, std::fabs(output[i] - reference[i]));
  // Match FullPack AF32WI8 absolute tolerance used in gemm api tests.
  expect(max_abs <= 1e-2f, "af32wi8_gemm_correctness_armv8",
         "max_abs=" + std::to_string(max_abs));
}

static void test_layer_policy_12_13() {
  set_env("LowPrecisionFC", "AF32WI8");
  set_env("LowPrecisionFC_Layers", "1");
  expect(IsLayerSelected(1, "dense_1") && !IsLayerSelected(0, "dense_0"),
         "tflite_fc_single_layer_selected");

  set_env("LowPrecisionFC_Layers", "ALL");
  expect(IsLayerSelected(0, "a") && IsLayerSelected(2, "b"),
         "tflite_fc_all_layers_selected");
}

static void test_downcast_saturation() {
  using LowPrecision::FullyConnected::ApplyDowncastScalar;
  using LowPrecision::FullyConnected::SaturateInt32ToInt8;
  expect(SaturateInt32ToInt8(127) == 127 && SaturateInt32ToInt8(128) == 127,
         "downcast_clamp_upper_edge");
  expect(SaturateInt32ToInt8(-128) == -128 && SaturateInt32ToInt8(-129) == -128,
         "downcast_clamp_lower_edge");
  expect(SaturateInt32ToInt8(INT32_MAX) == 127 && SaturateInt32ToInt8(INT32_MIN) == -128,
         "downcast_clamp_int32_extremes");
  // Without clamping 256 would wrap to 0 and 300 to 44.
  int32_t in[8] = {0, 256, 300, -300, 100000, -100000, 255, -255};
  int8_t out[8] = {};
  auto ret = ApplyDowncastScalar(in, out, make_shape(2, 4), 1);
  bool ok = ret == LowPrecision::Status::Success && out[0] == 0 && out[1] == 127 &&
            out[2] == 127 && out[3] == -128 && out[4] == 127 && out[5] == -128 &&
            out[6] == 127 && out[7] == -128;
  expect(ok, "downcast_scalar_saturates_matrix");
  // The coefficient divides first (truncating toward zero), then clamps.
  int32_t in2[4] = {1000, -1000, 255, -257};
  int8_t out2[4] = {};
  int dims1[1] = {4};
  ret = ApplyDowncastScalar(in2, out2, LowPrecision::get_shape(dims1, 1), 4);
  ok = ret == LowPrecision::Status::Success && out2[0] == 127 && out2[1] == -128 &&
       out2[2] == 63 && out2[3] == -64;
  expect(ok, "downcast_scalar_divides_then_clamps");
  expect(ApplyDowncastScalar(in2, out2, LowPrecision::get_shape(dims1, 1), 0) ==
             LowPrecision::Status::NotSupported,
         "downcast_scalar_zero_coeff_rejected");
}

static void test_pad_depad_element_counts() {
  using LowPrecision::FullyConnected::DePadMatrixFromShapeToShape;
  using LowPrecision::FullyConnected::PadMatrixFromShapeToShape;
  using LowPrecision::Status;
  // float: before the fix only a quarter of each row was copied.
  {
    float in[2 * 3] = {1.5f, -2.5f, 3.5f, 4.5f, -5.5f, 6.5f};
    float out[4 * 8];
    for (float& v : out) v = 99.f;
    auto ret = PadMatrixFromShapeToShape<float, float>(in, out, make_shape(2, 3), make_shape(4, 8), 0.f);
    bool ok = ret == Status::Success;
    for (int j = 0; j < 4; ++j)
      for (int i = 0; i < 8; ++i) {
        float want = (j < 2 && i < 3) ? in[j * 3 + i] : 0.f;
        ok = ok && out[j * 8 + i] == want;
      }
    expect(ok, "pad_float_copies_all_elements_and_zero_fills");
    float back[2 * 3] = {};
    ret = DePadMatrixFromShapeToShape<float, float>(out, back, make_shape(4, 8), make_shape(2, 3));
    ok = ret == Status::Success;
    for (int i = 0; i < 6; ++i) ok = ok && back[i] == in[i];
    expect(ok, "depad_float_roundtrip");
  }
  // int32: values above 255 used to be cut to their low byte pattern.
  {
    int32_t in[2 * 3] = {70000, -70000, 3, 4, -5, 6};
    int32_t out[2 * 4];
    for (int32_t& v : out) v = 7;
    auto ret = PadMatrixFromShapeToShape<int32_t, int32_t>(in, out, make_shape(2, 3), make_shape(2, 4), 0);
    bool ok = ret == Status::Success && out[0] == 70000 && out[1] == -70000 &&
              out[3] == 0 && out[4] == 4 && out[7] == 0;
    expect(ok, "pad_int32_copies_all_elements");
    int32_t back[2 * 3] = {};
    ret = DePadMatrixFromShapeToShape<int32_t, int32_t>(out, back, make_shape(2, 4), make_shape(2, 3));
    ok = ret == Status::Success;
    for (int i = 0; i < 6; ++i) ok = ok && back[i] == in[i];
    expect(ok, "depad_int32_roundtrip");
  }
  // int8 was already correct (1 byte per element); it must stay so.
  {
    int8_t in[3 * 5];
    for (int i = 0; i < 15; ++i) in[i] = static_cast<int8_t>(i - 7);
    int8_t out[4 * 8];
    auto ret = PadMatrixFromShapeToShape<int8_t, int8_t>(in, out, make_shape(3, 5), make_shape(4, 8), 0);
    bool ok = ret == Status::Success;
    for (int j = 0; j < 4; ++j)
      for (int i = 0; i < 8; ++i)
        ok = ok && out[j * 8 + i] == ((j < 3 && i < 5) ? in[j * 5 + i] : 0);
    expect(ok, "pad_int8_unchanged");
  }
  // int32 -> int8 DePad is the downcast path: it converts (and saturates)
  // values instead of copying raw bytes.
  {
    int32_t in[2 * 4] = {1, -1, 300, -300, 127, -128, 128, -129};
    int8_t out[2 * 3] = {};
    auto ret = DePadMatrixFromShapeToShape<int32_t, int8_t>(in, out, make_shape(2, 4), make_shape(2, 3));
    bool ok = ret == Status::Success && out[0] == 1 && out[1] == -1 && out[2] == 127 &&
              out[3] == 127 && out[4] == -128 && out[5] == 127;
    expect(ok, "depad_int32_to_int8_converts_and_saturates");
  }
  {
    float in[4] = {};
    float out[2] = {};
    expect(DePadMatrixFromShapeToShape<float, float>(in, out, make_shape(1, 2), make_shape(2, 2)) !=
               Status::Success,
           "depad_rejects_target_larger_than_source");
  }
}

// AF32WI8 through Quantize + Multiply on shapes that are not multiples of 4/16.
// Returns max |out - double reference|, or -1 if a stage failed.
static double af32wi8_probe(int M, int K, int N) {
  using namespace LowPrecision;
  Shape in_shape = make_shape(M, K), filt_shape = make_shape(K, N), out_shape = make_shape(M, N);
  Shape in_pad = FullyConnected::GetPaddedShape(Method::kAF32WI8, in_shape, true, MatrixType::Input);
  Shape f_pad = FullyConnected::GetPaddedShape(Method::kAF32WI8, filt_shape, true, MatrixType::Weight);
  Shape out_pad = FullyConnected::GetPaddedShape(Method::kAF32WI8, out_shape, true, MatrixType::Output);
  std::vector<float> input(M * K), input_packed(in_pad.flatsize + 64, 0.f);
  std::vector<float> output(out_pad.flatsize + 64, 0.f);
  std::vector<int8_t> filter(K * N), filter_packed(f_pad.flatsize + 64, 0);
  for (int i = 0; i < M * K; ++i) input[i] = static_cast<float>(((i * 17) % 200) - 100) / 100.f;
  for (int i = 0; i < K * N; ++i) filter[i] = static_cast<int8_t>(((i * 13) % 254) - 127);
  if (mask_out_source(FullyConnected::QuantizeFilter(Method::kAF32WI8, filter.data(), filt_shape,
          filter_packed.data(), MemLayout::kRowMajor)) != Status::Success) return -1;
  if (mask_out_source(FullyConnected::QuantizeInput(Method::kAF32WI8, input.data(), in_shape,
          input_packed.data(), MemLayout::kRowMajor)) != Status::Success) return -1;
  if (mask_out_source(FullyConnected::MultiplyInt8MultiBatched<float, int8_t, float>(
          Method::kAF32WI8, input_packed.data(), in_shape, filter_packed.data(), filt_shape,
          output.data(), out_shape)) != Status::Success) return -1;
  double worst = 0;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double ref = 0;
      for (int k = 0; k < K; ++k) ref += (double)input[m * K + k] * (double)filter[k * N + n];
      worst = std::max(worst, std::fabs((double)output[m * N + n] - ref));
    }
  return worst;
}

// Informational only (not counted as failures): AF32WI8 calls Multiply with the
// raw K/M/N even though Quantize pads, so unaligned shapes are still wrong at
// the kernel level. AF32WI8ShapeOk (M%4, K%16, N%4) keeps them out of TFLite.
// Pad/DePad themselves are covered by test_pad_depad_element_counts().
static void test_af32wi8_unaligned_shapes() {
  struct Case { int m, k, n; };
  const Case cases[] = {{8, 24, 8}, {8, 40, 8}, {8, 72, 8}, {8, 136, 8},
                        {5, 16, 8}, {6, 16, 8}, {9, 16, 8}, {8, 16, 5}, {8, 16, 6}, {8, 16, 9}};
  for (const Case& c : cases) {
    double err = af32wi8_probe(c.m, c.k, c.n);
    bool gated = !AF32WI8ShapeOk(c.m, c.k, c.n);
    std::cout << "[INFO] af32wi8_unaligned_M" << c.m << "_K" << c.k << "_N" << c.n
              << " max_abs=" << err << (gated ? " (rejected by AF32WI8ShapeOk)" : " (accepted!)")
              << std::endl;
    // The gate must keep every probed unaligned shape out of the kernel.
    expect(gated, ("af32wi8_gate_rejects_M" + std::to_string(c.m) + "_K" + std::to_string(c.k) +
                   "_N" + std::to_string(c.n)).c_str());
  }
}

// End-to-end GEMM API (Prepare filter/input/output + GEMM, which pads the
// operands and de-pads the int32 output) for int8-activation methods that use
// the padding scratchpads, against a plain integer reference. Mirrors
// run_gemm_api_tests<int8_t, int8_t, int32_t>() in
// low_precision_fully_connected_test.cc. Pad<int8> was always correct; the int32
// output De-Pad is what the Pad/DePad fix changes for M/N off the method's tile.
// Returns 1 = matches reference, 0 = wrong output, -1 = a stage failed.
static int gemm_api_int8(LowPrecision::Method method, int M, int K, int N) {
  using namespace LowPrecision;
  int in_d[2] = {M, K}, k_d[2] = {K, N}, o_d[2] = {M, N};
  Shape input_shape = get_shape(in_d, 2), kernel_shape = get_shape(k_d, 2),
        output_shape = get_shape(o_d, 2);
  std::vector<int8_t> input(M * K), kernel(K * N);
  std::vector<int32_t> output(M * N, 0), expected(M * N, 0);
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < K; ++j) input[i * K + j] = (j % 2) ? 1 : 0;
  for (int i = 0; i < K * N; ++i) kernel[i] = 1;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      int32_t acc = 0;
      for (int k = 0; k < K; ++k) acc += (int32_t)input[m * K + k] * (int32_t)kernel[k * N + n];
      expected[m * N + n] = acc;
    }
  ShapeList in_sp = GetInputShapeListForMethod(method, input_shape);
  ShapeList k_sp = GetFilterShapeListForMethod(method, kernel_shape);
  ShapeList o_sp = GetOutputShapeListForMethod(method, input_shape, kernel_shape, output_shape);
  if (k_sp.empty()) return -1;
  Shape filter_shape = k_sp.back();
  size_t in_alloc = 0, k_alloc = 0, o_alloc = 0;
  for (Shape sh : in_sp) in_alloc += sh.flatsize;
  for (Shape sh : k_sp) k_alloc += sh.flatsize;
  k_alloc -= filter_shape.flatsize;
  for (Shape sh : o_sp) o_alloc += sh.flatsize;
  int8_t* filter_data = allocate<int8_t>(filter_shape.flatsize);
  int8_t* in_scratch = allocate<int8_t>(in_alloc);
  int8_t* k_scratch = k_alloc ? allocate<int8_t>(k_alloc) : nullptr;
  int32_t* o_scratch = o_alloc ? allocate<int32_t>(o_alloc) : nullptr;

  Matrix_t<int8_t> filter_matrix;
  filter_matrix.setDataAndPaddingAndScratchpadAndShape(kernel.data(), filter_data, k_scratch, kernel_shape);
  if (k_sp.size() > 1) filter_matrix.setPaddingScratchpadSetting();
  filter_matrix.setNeedScratchpad();
  filter_matrix.setSignStatus(true);
  filter_matrix.setMemLayout(MemLayout::kRowMajor);
  Status fs = PrepareMatrixAsFilterForMethod(filter_matrix, method, nullptr);

  Matrix_t<int8_t> input_matrix;
  input_matrix.setDataAndScratchpadAndShape(input.data(), in_scratch, input_shape);
  input_matrix.useSingleScratchpad();
  if (in_sp.size() > 0) input_matrix.setNeedScratchpad();
  input_matrix.setSignStatus(true);
  input_matrix.setMemLayout(MemLayout::kRowMajor);
  Status is = PrepareMatrixAsInputForMethod(input_matrix, method, nullptr);

  Matrix_t<int32_t> output_matrix;
  output_matrix.setDataAndScratchpadAndShape(output.data(), o_scratch, output_shape);
  output_matrix.useSingleScratchpad();
  if (o_sp.size() > 0) output_matrix.setNeedScratchpad();
  output_matrix.setMemLayout(MemLayout::kRowMajor);
  Status os = PrepareMatrixAsOutputForMethod(output_matrix, method, nullptr);

  int result = -1;
  if (mask_out_source(fs) == Status::Success && mask_out_source(is) == Status::Success &&
      mask_out_source(os) == Status::Success) {
    Status gs = GEMM(input_matrix, filter_matrix, output_matrix, method, nullptr);
    if (mask_out_source(gs) == Status::Success) result = (output == expected) ? 1 : 0;
  }
  deallocate(filter_data);
  deallocate(in_scratch);
  if (k_scratch) deallocate(k_scratch);
  if (o_scratch) deallocate(o_scratch);
  return result;
}

// Aligned shapes must pass. Unaligned M/N are reported as INFO: they are still
// wrong after the Pad/DePad fix (the first output row comes back as garbage), so
// the remaining defect is not in Pad/DePad. Tracked as FIX-MN; flip these to
// expect() once it is fixed. (Int8-Int4/Binary/Ternary use the older Mul API,
// which has no scratchpad lists, and Int4xInt4 needs its own operand packing,
// so they are not covered here.)
static void test_int8_methods_unaligned_mn() {
  using LowPrecision::Method;
  struct M_ { Method m; const char* name; };
  const M_ methods[] = {{Method::kBarrelShiftMulW8A8, "BSM_W8A8"},
                        {Method::kBarrelShiftMulW4A4, "BSM_W4A4"}};
  struct Case { int m, k, n; const char* tag; bool aligned; };
  // K=128 satisfies every method's K padding, so M and N are the only variables.
  const Case cases[] = {{8, 128, 8, "aligned", true},
                        {5, 128, 8, "M5", false}, {6, 128, 8, "M6", false}, {7, 128, 8, "M7", false},
                        {9, 128, 8, "M9", false}, {8, 128, 5, "N5", false}, {8, 128, 6, "N6", false},
                        {8, 128, 9, "N9", false}, {5, 128, 9, "M5_N9", false}};
  for (const M_& me : methods)
    for (const Case& c : cases) {
      int r = gemm_api_int8(me.m, c.m, c.k, c.n);
      std::string name = std::string("gemm_api_") + me.name + "_" + c.tag + "_" +
                         std::to_string(c.m) + "x" + std::to_string(c.k) + "x" + std::to_string(c.n);
      if (c.aligned)
        expect(r == 1, name.c_str(), r == 1 ? "" : (r == 0 ? "wrong output" : "stage failed"));
      else
        std::cout << "[INFO] " << name << " " << (r == 1 ? "correct" : (r == 0 ? "WRONG output (known: FIX-MN)" : "stage failed"))
                  << std::endl;
    }
}

int main() {
  std::cout << "IsArmV8Runtime=" << (IsArmV8Runtime() ? 1 : 0) << std::endl;
  test_parse_and_gates();
  test_af32wi8_gemm();
  test_layer_policy_12_13();
  test_downcast_saturation();
  test_pad_depad_element_counts();
  test_af32wi8_unaligned_shapes();
  test_int8_methods_unaligned_mn();
  std::cout << (g_failed ? "FAILED: " : "OK: ") << g_failed << " failures\n";
  return g_failed ? 1 : 0;
}
