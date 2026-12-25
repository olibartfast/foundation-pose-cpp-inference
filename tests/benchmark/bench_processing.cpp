#include <foundationpose/processing_utils.hpp>
#include <benchmark/benchmark.h>
#include <opencv2/opencv.hpp>

using namespace foundationpose;

static void BM_Depth2XYZMap(benchmark::State &state)
{
    cv::Mat depth(480, 640, CV_32F, cv::Scalar(1.0f));
    Intrinsics K{525.f, 0.f, 320.f, 0.f, 525.f, 240.f, 0.f, 0.f, 1.f};
    for (auto _ : state) {
        auto xyz = depth2xyzmap(depth, K);
        benchmark::DoNotOptimize(xyz);
    }
}
BENCHMARK(BM_Depth2XYZMap);

BENCHMARK_MAIN();
