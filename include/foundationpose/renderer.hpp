#pragma once

#include <foundationpose/mesh.hpp>

#include <Eigen/Core>
#include <array>
#include <opencv2/opencv.hpp>
#include <vector>

namespace foundationpose {

/**
 * OpenGL offscreen renderer using EGL (no display required).
 *
 * Renders the mesh at a batch of candidate poses and returns per-pose:
 *   - rgb_renders:  one (H, W, 3) CV_8UC3 image per pose
 *   - xyz_renders:  one (H, W, 3) CV_32FC3 XYZ-map per pose
 */
class Renderer {
  public:
    Renderer(int width, int height);
    ~Renderer();

    Renderer(const Renderer &) = delete;
    Renderer &operator=(const Renderer &) = delete;
    Renderer(Renderer &&) = delete;
    Renderer &operator=(Renderer &&) = delete;

    /** Upload mesh to GPU buffers. Call once after loading the mesh. */
    void upload_mesh(const Mesh &mesh, bool use_texture = true);

    /**
     * Ensure the framebuffer matches the input frame size, recreating the
     * colour/XYZ/depth attachments when it changes. Mesh GPU buffers are
     * preserved. Must be called with the input frame size before
     * render_batch so the projection (built from full-res K) agrees with
     * the render target.
     */
    void ensure_size(int width, int height);

    /**
     * Render the mesh at each pose into the renderer's current width_/height_
     * target using full-frame projection (used by the demo renderer).
     *
     * @param poses     Candidate poses (object-in-camera), 4×4 column-major float.
     * @param K         Camera intrinsics.
     * @param rgb_out   Filled with B RGB images  (H, W, 3) CV_8UC3.
     * @param xyz_out   Filled with B XYZ maps    (H, W, 3) CV_32FC3.
     */
    void render_batch(const std::vector<Eigen::Matrix4f> &poses, const std::array<float, 9> &K,
                      std::vector<cv::Mat> &rgb_out, std::vector<cv::Mat> &xyz_out);

    /**
     * Render directly into crop targets (renderer width_/height_, normally
     * 160×160) using upstream-style bbox2d clip transforms derived from
     * `tf_to_crops`. K and source dimensions refer to the original frame; no
     * full-resolution readback or post-warp is needed for rendered crops.
     */
    void render_batch_crops(const std::vector<Eigen::Matrix4f> &poses, const std::array<float, 9> &K, int src_width,
                            int src_height, const std::vector<cv::Mat> &tf_to_crops, std::vector<cv::Mat> &rgb_out,
                            std::vector<cv::Mat> &xyz_out);

  private:
    void init_egl();
    void init_gl();
    void make_current();
    void init_attachments(); // (re)create FBO attachments for width_/height_
    void upload_texture(const Mesh &mesh, bool use_texture);
    void render_batch_impl(const std::vector<Eigen::Matrix4f> &poses, const std::array<float, 9> &K, int src_width,
                           int src_height, const std::vector<cv::Mat> *tf_to_crops, std::vector<cv::Mat> &rgb_out,
                           std::vector<cv::Mat> &xyz_out);
    void destroy();

    int width_;
    int height_;

    // EGL handles (stored as void* to avoid including EGL headers in this header)
    void *egl_display_{nullptr};
    void *egl_context_{nullptr};
    void *egl_surface_{nullptr};

    // OpenGL object IDs
    unsigned int fbo_{0};
    unsigned int rbo_color_{0};
    unsigned int rbo_xyz_{0};
    unsigned int rbo_depth_{0};
    unsigned int vao_{0};
    unsigned int vbo_pos_{0};
    unsigned int vbo_norm_{0};
    unsigned int vbo_uv_{0};
    unsigned int ibo_{0};
    unsigned int texture_id_{0};
    unsigned int shader_program_{0};

    int n_indices_{0};
    int n_vertices_{0};
    bool has_texture_{false};
};

} // namespace foundationpose
