// Run a convolution with a cuDNN algorithm whose workspace fits a cap.
//
// PyTorch picks convolution algorithms for speed and takes whatever workspace they ask for. On a
// 143 GB H200 that can be most of the peak: VGG-16's first backward-weight call alone allocates
// 9,703 MiB, 56% of that program's peak, and no torch.backends switch caps it
// (cudnn.benchmark off changes nothing, deterministic changes nothing).
//
// Here cudnnGet*Algorithm_v7 enumerates the algorithms for the problem -- already ordered by the
// time cuDNN expects -- and the first one that both is supported and asks for no more than the cap
// runs. FP32 stays FP32: the descriptor keeps the math type ATen set for allow_tf32 = false
// (CUDNN_FMA_MATH); overriding it to CUDNN_DEFAULT_MATH would let TF32 in through the back door,
// which is the bug that cost a day on the MONeT port.

#include <torch/extension.h>
#include <ATen/cudnn/Descriptors.h>
#include <ATen/cudnn/Handle.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cudnn.h>

#include <vector>

using at::Tensor;

namespace {

struct Args {
  cudnnHandle_t handle;
  at::native::TensorDescriptor idesc, odesc;
  at::native::FilterDescriptor wdesc;
  at::native::ConvolutionDescriptor cdesc;
};

void setup(Args& args, const Tensor& input, const Tensor& weight, const Tensor& output,
           at::IntArrayRef padding, at::IntArrayRef stride, at::IntArrayRef dilation, int64_t groups) {
  args.handle = at::native::getCudnnHandle();
  args.idesc.set(input);
  args.odesc.set(output);
  args.wdesc.set(weight, input.suggest_memory_format(), 0);
  std::vector<int> pad(padding.begin(), padding.end());
  std::vector<int> str(stride.begin(), stride.end());
  std::vector<int> dil(dilation.begin(), dilation.end());
  // allow_tf32 = false: FP32 convolutions stay FP32
  args.cdesc.set(CUDNN_DATA_FLOAT, (int)input.dim() - 2, pad.data(), str.data(), dil.data(), (int)groups, false);
}

Tensor workspace(size_t bytes, const Tensor& like) {
  return at::empty({(int64_t)bytes}, like.options().dtype(at::kByte));
}

}  // namespace

// Returns, per algorithm cuDNN reports for this problem: its index, its workspace in bytes, and
// whether it is supported. Used to see what a cap would leave, without running anything.
std::vector<std::vector<int64_t>> forward_algorithms(
    Tensor input, Tensor weight, Tensor output,
    std::vector<int64_t> padding, std::vector<int64_t> stride, std::vector<int64_t> dilation, int64_t groups) {
  Args args;
  setup(args, input, weight, output, padding, stride, dilation, groups);
  int count = 0;
  AT_CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithmMaxCount(args.handle, &count));
  std::vector<cudnnConvolutionFwdAlgoPerf_t> perf(count);
  int returned = 0;
  AT_CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(args.handle, args.idesc.desc(), args.wdesc.desc(),
      args.cdesc.desc(), args.odesc.desc(), count, &returned, perf.data()));
  std::vector<std::vector<int64_t>> out;
  for (int i = 0; i < returned; ++i)
    out.push_back({(int64_t)perf[i].algo, (int64_t)perf[i].memory, (int64_t)(perf[i].status == CUDNN_STATUS_SUCCESS)});
  return out;
}

Tensor convolution_forward(Tensor input, Tensor weight, Tensor output,
                           std::vector<int64_t> padding, std::vector<int64_t> stride,
                           std::vector<int64_t> dilation, int64_t groups, int64_t cap_bytes) {
  Args args;
  setup(args, input, weight, output, padding, stride, dilation, groups);
  int count = 0;
  AT_CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithmMaxCount(args.handle, &count));
  std::vector<cudnnConvolutionFwdAlgoPerf_t> perf(count);
  int returned = 0;
  AT_CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(args.handle, args.idesc.desc(), args.wdesc.desc(),
      args.cdesc.desc(), args.odesc.desc(), count, &returned, perf.data()));
  at::Half one_h;
  (void)one_h;
  float one = 1.f, zero = 0.f;
  for (int i = 0; i < returned; ++i) {
    if (perf[i].status != CUDNN_STATUS_SUCCESS) continue;
    if (cap_bytes >= 0 && (int64_t)perf[i].memory > cap_bytes) continue;
    Tensor ws = workspace(perf[i].memory, input);
    cudnnStatus_t st = cudnnConvolutionForward(args.handle, &one, args.idesc.desc(), input.data_ptr(),
        args.wdesc.desc(), weight.data_ptr(), args.cdesc.desc(), perf[i].algo, ws.data_ptr(),
        perf[i].memory, &zero, args.odesc.desc(), output.data_ptr());
    if (st == CUDNN_STATUS_SUCCESS) return output;
  }
  TORCH_CHECK(false, "no forward algorithm within the workspace cap");
}

Tensor convolution_backward_input(Tensor grad_output, Tensor weight, Tensor grad_input,
                                  std::vector<int64_t> padding, std::vector<int64_t> stride,
                                  std::vector<int64_t> dilation, int64_t groups, int64_t cap_bytes) {
  Args args;
  setup(args, grad_input, weight, grad_output, padding, stride, dilation, groups);
  int count = 0;
  AT_CUDNN_CHECK(cudnnGetConvolutionBackwardDataAlgorithmMaxCount(args.handle, &count));
  std::vector<cudnnConvolutionBwdDataAlgoPerf_t> perf(count);
  int returned = 0;
  AT_CUDNN_CHECK(cudnnGetConvolutionBackwardDataAlgorithm_v7(args.handle, args.wdesc.desc(), args.odesc.desc(),
      args.cdesc.desc(), args.idesc.desc(), count, &returned, perf.data()));
  float one = 1.f, zero = 0.f;
  for (int i = 0; i < returned; ++i) {
    if (perf[i].status != CUDNN_STATUS_SUCCESS) continue;
    if (cap_bytes >= 0 && (int64_t)perf[i].memory > cap_bytes) continue;
    Tensor ws = workspace(perf[i].memory, grad_output);
    cudnnStatus_t st = cudnnConvolutionBackwardData(args.handle, &one, args.wdesc.desc(), weight.data_ptr(),
        args.odesc.desc(), grad_output.data_ptr(), args.cdesc.desc(), perf[i].algo, ws.data_ptr(),
        perf[i].memory, &zero, args.idesc.desc(), grad_input.data_ptr());
    if (st == CUDNN_STATUS_SUCCESS) return grad_input;
  }
  TORCH_CHECK(false, "no backward-data algorithm within the workspace cap");
}

Tensor convolution_backward_weight(Tensor grad_output, Tensor input, Tensor grad_weight,
                                   std::vector<int64_t> padding, std::vector<int64_t> stride,
                                   std::vector<int64_t> dilation, int64_t groups, int64_t cap_bytes) {
  Args args;
  setup(args, input, grad_weight, grad_output, padding, stride, dilation, groups);
  int count = 0;
  AT_CUDNN_CHECK(cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(args.handle, &count));
  std::vector<cudnnConvolutionBwdFilterAlgoPerf_t> perf(count);
  int returned = 0;
  AT_CUDNN_CHECK(cudnnGetConvolutionBackwardFilterAlgorithm_v7(args.handle, args.idesc.desc(), args.odesc.desc(),
      args.cdesc.desc(), args.wdesc.desc(), count, &returned, perf.data()));
  float one = 1.f, zero = 0.f;
  for (int i = 0; i < returned; ++i) {
    if (perf[i].status != CUDNN_STATUS_SUCCESS) continue;
    if (cap_bytes >= 0 && (int64_t)perf[i].memory > cap_bytes) continue;
    Tensor ws = workspace(perf[i].memory, input);
    cudnnStatus_t st = cudnnConvolutionBackwardFilter(args.handle, &one, args.idesc.desc(), input.data_ptr(),
        args.odesc.desc(), grad_output.data_ptr(), args.cdesc.desc(), perf[i].algo, ws.data_ptr(),
        perf[i].memory, &zero, args.wdesc.desc(), grad_weight.data_ptr());
    if (st == CUDNN_STATUS_SUCCESS) return grad_weight;
  }
  TORCH_CHECK(false, "no backward-filter algorithm within the workspace cap");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward_algorithms", &forward_algorithms, "algorithms cuDNN reports, with their workspace");
  m.def("convolution_forward", &convolution_forward, "forward with the first algorithm inside the cap");
  m.def("convolution_backward_input", &convolution_backward_input, "backward data inside the cap");
  m.def("convolution_backward_weight", &convolution_backward_weight, "backward filter inside the cap");
}
