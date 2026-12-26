#include <foundationpose/backends/inference_backend.hpp>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace foundationpose::backend;

namespace {

TensorContract tensor(std::string name, std::vector<int64_t> shape, bool is_float32 = true) {
    return TensorContract{std::move(name), std::move(shape), is_float32};
}

ModelIOContract refiner_contract() {
    ModelIOContract io;
    io.inputs = {tensor("A", {-1, 6, 160, 160}), tensor("B", {-1, 6, 160, 160})};
    io.outputs = {tensor("trans", {-1, 3}), tensor("rot", {-1, 3})};
    return io;
}

ModelIOContract scorer_contract() {
    ModelIOContract io;
    io.inputs = {tensor("A", {-1, 6, 160, 160}), tensor("B", {-1, 6, 160, 160})};
    io.outputs = {tensor("score", {-1})};
    return io;
}

} // namespace

TEST(ModelContract, AcceptsRefinerContract) {
    EXPECT_EQ(validate_model_io(refiner_contract(), {1, 6, 160, 160}, "refiner.onnx"), ModelKind::Refiner);
}

TEST(ModelContract, AcceptsScorerContract) {
    EXPECT_EQ(validate_model_io(scorer_contract(), {2, 6, 160, 160}, "scorer.onnx"), ModelKind::Scorer);
}

TEST(ModelContract, RejectsWrongInputCount) {
    auto io = refiner_contract();
    io.inputs.pop_back();
    EXPECT_THROW(validate_model_io(io, {1, 6, 160, 160}), std::runtime_error);
}

TEST(ModelContract, RejectsWrongInputNameOrOrder) {
    auto swapped = refiner_contract();
    std::swap(swapped.inputs[0], swapped.inputs[1]);
    EXPECT_THROW(validate_model_io(swapped, {1, 6, 160, 160}), std::runtime_error);

    auto renamed = refiner_contract();
    renamed.inputs[1].name = "input";
    EXPECT_THROW(validate_model_io(renamed, {1, 6, 160, 160}), std::runtime_error);
}

TEST(ModelContract, RejectsNonFloat32Input) {
    auto io = refiner_contract();
    io.inputs[0].is_float32 = false;
    EXPECT_THROW(validate_model_io(io, {1, 6, 160, 160}), std::runtime_error);
}

TEST(ModelContract, RejectsFixedBatchInput) {
    auto io = refiner_contract();
    io.inputs[0].shape[0] = 1;
    EXPECT_THROW(validate_model_io(io, {1, 6, 160, 160}), std::runtime_error);
}

TEST(ModelContract, RejectsWrongInputLayout) {
    auto wrong_channels = refiner_contract();
    wrong_channels.inputs[0].shape[1] = 4;
    EXPECT_THROW(validate_model_io(wrong_channels, {1, 6, 160, 160}), std::runtime_error);

    auto wrong_spatial = refiner_contract();
    wrong_spatial.inputs[1].shape[2] = 128;
    EXPECT_THROW(validate_model_io(wrong_spatial, {1, 6, 160, 160}), std::runtime_error);

    EXPECT_THROW(validate_model_io(refiner_contract(), {1, 6, 128, 160}), std::runtime_error);
}

TEST(ModelContract, RejectsWrongOutputContract) {
    auto wrong_name = scorer_contract();
    wrong_name.outputs[0].name = "score_logit";
    EXPECT_THROW(validate_model_io(wrong_name, {1, 6, 160, 160}), std::runtime_error);

    auto wrong_shape = scorer_contract();
    wrong_shape.outputs[0].shape = {-1, 1};
    EXPECT_THROW(validate_model_io(wrong_shape, {1, 6, 160, 160}), std::runtime_error);

    auto wrong_dtype = refiner_contract();
    wrong_dtype.outputs[1].is_float32 = false;
    EXPECT_THROW(validate_model_io(wrong_dtype, {1, 6, 160, 160}), std::runtime_error);

    auto unknown = scorer_contract();
    unknown.outputs = {tensor("logits", {-1})};
    EXPECT_THROW(validate_model_io(unknown, {1, 6, 160, 160}), std::runtime_error);
}
