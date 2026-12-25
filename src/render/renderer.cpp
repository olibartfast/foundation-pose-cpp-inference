#include <foundationpose/renderer.hpp>

#define GL_GLEXT_PROTOTYPES 1
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef EGL_PLATFORM_SURFACELESS_EXT
#define EGL_PLATFORM_SURFACELESS_EXT 0x31DB
#endif

// Minimal GLSL shaders ---------------------------------------------------------
// Vertex shader: transforms vertices, outputs view-space position, normal and UV.
static const char *kVertexShader = R"(
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;

uniform mat4 uMV;    // model-view in CV convention (+Z forward) -> varyings
uniform mat4 uMVgl;  // model-view in GL convention (-Z forward) -> clip pos
uniform mat4 uP;     // projection
uniform mat4 uCrop;  // clip-space crop/ROI transform (identity for full frame)

out vec3 vPosCam;   // position in camera space (CV convention, metres)
out vec3 vNormal;
out vec2 vUV;
out float vDiffuse;

void main() {
    vec4 posCam = uMV * vec4(aPos, 1.0);
    vPosCam  = posCam.xyz;
    vec3 n = normalize(mat3(uMV) * aNormal);
    vNormal  = n;
    // Upstream nvdiffrast_render computes diffuse intensity per vertex and
    // interpolates it across the triangle (light_dir_neg = -Z, clip [0,1]).
    vDiffuse = max(dot(n, normalize(vec3(0.0, 0.0, -1.0))), 0.0);
    vUV      = aUV;
    gl_Position = uCrop * uP * uMVgl * vec4(aPos, 1.0);
}
)";

// Fragment shader: outputs RGB (textured + upstream-style ambient/diffuse) and
// XYZ (camera-space position). Attachment 0 = RGB, attachment 1 = XYZ.
static const char *kFragmentShader = R"(
#version 330 core
in vec3 vPosCam;
in vec3 vNormal;
in vec2 vUV;
in float vDiffuse;

uniform sampler2D uTex;

layout(location = 0) out vec4 fragRGB;
layout(location = 1) out vec4 fragXYZ;

void main() {
    vec3 base = texture(uTex, vUV).rgb;
    // Upstream nvdiffrast_render: ambient=0.8, diffuse=0.5,
    // light_color=base texture colour, diffuse interpolated from vertices.
    vec3 color = base * 0.8 + base * vDiffuse * 0.5;

    fragRGB = vec4(clamp(color, 0.0, 1.0), 1.0);
    fragXYZ = vec4(vPosCam, 1.0);
}
)";

namespace foundationpose {

// Helper: compile + link shader program ----------------------------------------
static unsigned int compile_shader(const char *vert_src, const char *frag_src) {
    auto check = [](unsigned int id, bool is_program) {
        int ok = 0;
        char log[512];
        if (is_program) {
            glGetProgramiv(id, GL_LINK_STATUS, &ok);
            if (ok == 0) {
                glGetProgramInfoLog(id, 512, nullptr, log);
                throw std::runtime_error(std::string("Shader link error: ") + log);
            }
        } else {
            glGetShaderiv(id, GL_COMPILE_STATUS, &ok);
            if (ok == 0) {
                glGetShaderInfoLog(id, 512, nullptr, log);
                throw std::runtime_error(std::string("Shader compile error: ") + log);
            }
        }
    };

    unsigned int vert = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vert, 1, &vert_src, nullptr);
    glCompileShader(vert);
    check(vert, false);

    unsigned int frag = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(frag, 1, &frag_src, nullptr);
    glCompileShader(frag);
    check(frag, false);

    unsigned int prog = glCreateProgram();
    glAttachShader(prog, vert);
    glAttachShader(prog, frag);
    glLinkProgram(prog);
    check(prog, true);

    glDeleteShader(vert);
    glDeleteShader(frag);
    return prog;
}

// Load OpenGL function pointers not in gl.h ------------------------------------
static PFNGLGENFRAMEBUFFERSPROC glGenFramebuffers_fp = nullptr;
static PFNGLBINDFRAMEBUFFERPROC glBindFramebuffer_fp = nullptr;
static PFNGLFRAMEBUFFERRENDERBUFFERPROC glFramebufferRenderbuffer_fp = nullptr;
static PFNGLGENRENDERBUFFERSPROC glGenRenderbuffers_fp = nullptr;
static PFNGLBINDRENDERBUFFERPROC glBindRenderbuffer_fp = nullptr;
static PFNGLRENDERBUFFERSTORAGEPROC glRenderbufferStorage_fp = nullptr;
static PFNGLCHECKFRAMEBUFFERSTATUSPROC glCheckFramebufferStatus_fp = nullptr;
static PFNGLDELETEFRAMEBUFFERSPROC glDeleteFramebuffers_fp = nullptr;
static PFNGLDELETERENDERBUFFERSPROC glDeleteRenderbuffers_fp = nullptr;
static PFNGLDRAWBUFFERSPROC glDrawBuffers_fp = nullptr;
static PFNGLGENVERTEXARRAYSPROC glGenVertexArrays_fp = nullptr;
static PFNGLBINDVERTEXARRAYPROC glBindVertexArray_fp = nullptr;
static PFNGLGENBUFFERSPROC glGenBuffers_fp = nullptr;
static PFNGLBINDBUFFERPROC glBindBuffer_fp = nullptr;
static PFNGLBUFFERDATAPROC glBufferData_fp = nullptr;
static PFNGLENABLEVERTEXATTRIBARRAYPROC glEnableVertexAttribArray_fp = nullptr;
static PFNGLVERTEXATTRIBPOINTERPROC glVertexAttribPointer_fp = nullptr;
static PFNGLUSEPROGRAMPROC glUseProgram_fp = nullptr;
static PFNGLGETUNIFORMLOCATIONPROC glGetUniformLocation_fp = nullptr;
static PFNGLUNIFORMMATRIX4FVPROC glUniformMatrix4fv_fp = nullptr;
static PFNGLDELETEVERTEXARRAYSPROC glDeleteVertexArrays_fp = nullptr;
static PFNGLDELETEBUFFERSPROC glDeleteBuffers_fp = nullptr;
static PFNGLDELETEPROGRAMPROC glDeleteProgram_fp = nullptr;
static PFNGLFRAMEBUFFERTEXTURE2DPROC glFramebufferTexture2D_fp = nullptr;

static void load_gl_procs() {
#define LOAD(name, type) name##_fp = reinterpret_cast<type>(eglGetProcAddress(#name))
    LOAD(glGenFramebuffers, PFNGLGENFRAMEBUFFERSPROC);
    LOAD(glBindFramebuffer, PFNGLBINDFRAMEBUFFERPROC);
    LOAD(glFramebufferRenderbuffer, PFNGLFRAMEBUFFERRENDERBUFFERPROC);
    LOAD(glGenRenderbuffers, PFNGLGENRENDERBUFFERSPROC);
    LOAD(glBindRenderbuffer, PFNGLBINDRENDERBUFFERPROC);
    LOAD(glRenderbufferStorage, PFNGLRENDERBUFFERSTORAGEPROC);
    LOAD(glCheckFramebufferStatus, PFNGLCHECKFRAMEBUFFERSTATUSPROC);
    LOAD(glDeleteFramebuffers, PFNGLDELETEFRAMEBUFFERSPROC);
    LOAD(glDeleteRenderbuffers, PFNGLDELETERENDERBUFFERSPROC);
    LOAD(glDrawBuffers, PFNGLDRAWBUFFERSPROC);
    LOAD(glGenVertexArrays, PFNGLGENVERTEXARRAYSPROC);
    LOAD(glBindVertexArray, PFNGLBINDVERTEXARRAYPROC);
    LOAD(glGenBuffers, PFNGLGENBUFFERSPROC);
    LOAD(glBindBuffer, PFNGLBINDBUFFERPROC);
    LOAD(glBufferData, PFNGLBUFFERDATAPROC);
    LOAD(glEnableVertexAttribArray, PFNGLENABLEVERTEXATTRIBARRAYPROC);
    LOAD(glVertexAttribPointer, PFNGLVERTEXATTRIBPOINTERPROC);
    LOAD(glUseProgram, PFNGLUSEPROGRAMPROC);
    LOAD(glGetUniformLocation, PFNGLGETUNIFORMLOCATIONPROC);
    LOAD(glUniformMatrix4fv, PFNGLUNIFORMMATRIX4FVPROC);
    LOAD(glDeleteVertexArrays, PFNGLDELETEVERTEXARRAYSPROC);
    LOAD(glDeleteBuffers, PFNGLDELETEBUFFERSPROC);
    LOAD(glDeleteProgram, PFNGLDELETEPROGRAMPROC);
    LOAD(glFramebufferTexture2D, PFNGLFRAMEBUFFERTEXTURE2DPROC);
#undef LOAD
}

// ---------------------------------------------------------------------------

Renderer::Renderer(int width, int height) : width_(width), height_(height) {
    init_egl();
    init_gl();
}

Renderer::~Renderer() { destroy(); }

void Renderer::init_egl() {
    // Headless-safe display acquisition: the default display fails on VMs
    // whose DRI node cannot initialise (e.g. cloud GPU boxes without a
    // modesetting driver). Fall back to the surfaceless platform, which only
    // needs software rasterisation for our pbuffer target.
    EGLDisplay display = EGL_NO_DISPLAY;

    EGLDisplay default_display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (default_display != EGL_NO_DISPLAY) {
        EGLint major = 0;
        EGLint minor = 0;
        if (eglInitialize(default_display, &major, &minor) != EGL_FALSE) {
            display = default_display;
        }
    }

    if (display == EGL_NO_DISPLAY) {
        const char *client_exts = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
        const std::string exts = (client_exts != nullptr) ? client_exts : "";
        const bool has_base = exts.find("EGL_EXT_platform_base") != std::string::npos;
        const bool has_surfaceless = exts.find("EGL_MESA_platform_surfaceless") != std::string::npos ||
                                     exts.find("EGL_EXT_platform_surfaceless") != std::string::npos;
        if (has_base && has_surfaceless) {
            auto get_platform_display =
                reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
            if (get_platform_display != nullptr) {
                const EGLint platform = (exts.find("EGL_MESA_platform_surfaceless") != std::string::npos)
                                            ? EGL_PLATFORM_SURFACELESS_MESA
                                            : EGL_PLATFORM_SURFACELESS_EXT;
                EGLDisplay sl_display = get_platform_display(platform, EGL_DEFAULT_DISPLAY, nullptr);
                if (sl_display != EGL_NO_DISPLAY) {
                    EGLint major = 0;
                    EGLint minor = 0;
                    if (eglInitialize(sl_display, &major, &minor) != EGL_FALSE) {
                        display = sl_display;
                    }
                }
            }
        }
    }

    if (display == EGL_NO_DISPLAY) {
        throw std::runtime_error("EGL: failed to initialise (default + surfaceless)");
    }

    // clang-format off
    static const EGLint config_attribs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_BLUE_SIZE,  8,
        EGL_GREEN_SIZE, 8,
        EGL_RED_SIZE,   8,
        EGL_DEPTH_SIZE, 24,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_NONE
    };
    // clang-format on

    EGLConfig config{};
    EGLint num_configs = 0;
    eglChooseConfig(display, config_attribs, &config, 1, &num_configs);
    if (num_configs == 0) {
        throw std::runtime_error("EGL: no matching config");
    }

    static const EGLint pbuffer_attribs[] = {
        EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE,
    };
    EGLSurface surface = eglCreatePbufferSurface(display, config, pbuffer_attribs);

    eglBindAPI(EGL_OPENGL_API);

    static const EGLint ctx_attribs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3, EGL_NONE,
    };
    EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, ctx_attribs);
    if (context == EGL_NO_CONTEXT) {
        throw std::runtime_error("EGL: failed to create context");
    }

    eglMakeCurrent(display, surface, surface, context);

    egl_display_ = static_cast<void *>(display);
    egl_context_ = static_cast<void *>(context);
    egl_surface_ = static_cast<void *>(surface);

    load_gl_procs();
}

void Renderer::init_gl() {
    shader_program_ = compile_shader(kVertexShader, kFragmentShader);

    // Framebuffer object; attachments are created by init_attachments().
    glGenFramebuffers_fp(1, &fbo_);
    init_attachments();
}

void Renderer::make_current() {
    if (egl_display_ != nullptr && egl_context_ != nullptr && egl_surface_ != nullptr) {
        auto *display = static_cast<EGLDisplay>(egl_display_);
        auto *surface = static_cast<EGLSurface>(egl_surface_);
        auto *context = static_cast<EGLContext>(egl_context_);
        eglMakeCurrent(display, surface, surface, context);
    }
}

void Renderer::ensure_size(int width, int height) {
    if (width == width_ && height == height_ && fbo_ != 0u) {
        return;
    }
    make_current();
    width_ = width;
    height_ = height;
    glBindFramebuffer_fp(GL_FRAMEBUFFER, fbo_);
    init_attachments();
}

void Renderer::init_attachments() {
    glBindFramebuffer_fp(GL_FRAMEBUFFER, fbo_);

    // Drop previous attachments (if any) before recreating.
    if (rbo_color_ != 0u) {
        glDeleteRenderbuffers_fp(1, &rbo_color_);
        rbo_color_ = 0u;
    }
    if (rbo_xyz_ != 0u) {
        glDeleteRenderbuffers_fp(1, &rbo_xyz_);
        rbo_xyz_ = 0u;
    }
    if (rbo_depth_ != 0u) {
        glDeleteRenderbuffers_fp(1, &rbo_depth_);
        rbo_depth_ = 0u;
    }

    // Framebuffer with two colour attachments (RGB + XYZ) + depth
    glGenRenderbuffers_fp(1, &rbo_color_);
    glBindRenderbuffer_fp(GL_RENDERBUFFER, rbo_color_);
    glRenderbufferStorage_fp(GL_RENDERBUFFER, GL_RGB8, width_, height_);
    glFramebufferRenderbuffer_fp(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbo_color_);

    glGenRenderbuffers_fp(1, &rbo_xyz_);
    glBindRenderbuffer_fp(GL_RENDERBUFFER, rbo_xyz_);
    glRenderbufferStorage_fp(GL_RENDERBUFFER, GL_RGB32F, width_, height_);
    glFramebufferRenderbuffer_fp(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_RENDERBUFFER, rbo_xyz_);

    glGenRenderbuffers_fp(1, &rbo_depth_);
    glBindRenderbuffer_fp(GL_RENDERBUFFER, rbo_depth_);
    glRenderbufferStorage_fp(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width_, height_);
    glFramebufferRenderbuffer_fp(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbo_depth_);

    const std::array<GLenum, 2> draw_buffers{GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers_fp(2, draw_buffers.data());

    if (glCheckFramebufferStatus_fp(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        throw std::runtime_error("OpenGL: framebuffer incomplete");
    }

    glViewport(0, 0, width_, height_);
    glEnable(GL_DEPTH_TEST);
}

void Renderer::upload_texture(const Mesh &mesh, bool use_texture) {
    const bool use_mesh_texture = use_texture && mesh.has_texture() && mesh.uvs.size() == mesh.vertices.size();
    const int tex_w = use_mesh_texture ? mesh.texture_width : 1;
    const int tex_h = use_mesh_texture ? mesh.texture_height : 1;
    std::vector<uint8_t> fallback_rgb{128, 128, 128};
    const uint8_t *pixels = use_mesh_texture ? mesh.texture_rgb.data() : fallback_rgb.data();

    glGenTextures(1, &texture_id_);
    glBindTexture(GL_TEXTURE_2D, texture_id_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, tex_w, tex_h, 0, GL_RGB, GL_UNSIGNED_BYTE, pixels);
    has_texture_ = use_mesh_texture;
}

void Renderer::upload_mesh(const Mesh &mesh, bool use_texture) {
    make_current();
    if (vao_ != 0u) {
        glDeleteVertexArrays_fp(1, &vao_);
        vao_ = 0u;
    }
    if (vbo_pos_ != 0u) {
        glDeleteBuffers_fp(1, &vbo_pos_);
        vbo_pos_ = 0u;
    }
    if (vbo_norm_ != 0u) {
        glDeleteBuffers_fp(1, &vbo_norm_);
        vbo_norm_ = 0u;
    }
    if (vbo_uv_ != 0u) {
        glDeleteBuffers_fp(1, &vbo_uv_);
        vbo_uv_ = 0u;
    }
    if (ibo_ != 0u) {
        glDeleteBuffers_fp(1, &ibo_);
        ibo_ = 0u;
    }
    if (texture_id_ != 0u) {
        glDeleteTextures(1, &texture_id_);
        texture_id_ = 0u;
    }

    glGenVertexArrays_fp(1, &vao_);
    glBindVertexArray_fp(vao_);

    glGenBuffers_fp(1, &vbo_pos_);
    glBindBuffer_fp(GL_ARRAY_BUFFER, vbo_pos_);
    glBufferData_fp(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(mesh.vertices.size() * 3 * sizeof(float)),
                    mesh.vertices.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray_fp(0);
    glVertexAttribPointer_fp(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

    if (!mesh.normals.empty()) {
        glGenBuffers_fp(1, &vbo_norm_);
        glBindBuffer_fp(GL_ARRAY_BUFFER, vbo_norm_);
        glBufferData_fp(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(mesh.normals.size() * 3 * sizeof(float)),
                        mesh.normals.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray_fp(1);
        glVertexAttribPointer_fp(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    }

    if (!mesh.uvs.empty() && mesh.uvs.size() == mesh.vertices.size()) {
        glGenBuffers_fp(1, &vbo_uv_);
        glBindBuffer_fp(GL_ARRAY_BUFFER, vbo_uv_);
        glBufferData_fp(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(mesh.uvs.size() * 2 * sizeof(float)), mesh.uvs.data(),
                        GL_STATIC_DRAW);
        glEnableVertexAttribArray_fp(2);
        glVertexAttribPointer_fp(2, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    }

    glGenBuffers_fp(1, &ibo_);
    glBindBuffer_fp(GL_ELEMENT_ARRAY_BUFFER, ibo_);
    glBufferData_fp(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(mesh.indices.size() * sizeof(uint32_t)),
                    mesh.indices.data(), GL_STATIC_DRAW);

    n_indices_ = static_cast<int>(mesh.indices.size());
    n_vertices_ = static_cast<int>(mesh.vertices.size());
    (void)n_vertices_;
    upload_texture(mesh, use_texture);
    glBindVertexArray_fp(0);
}

// Build an OpenGL projection matrix from camera intrinsics
static Eigen::Matrix4f make_projection(const std::array<float, 9> &K, int w, int h, float near_val = 0.001f,
                                       float far_val = 100.f) {
    const float fx = K[0];
    const float fy = K[4];
    const float cx = K[2];
    const float cy = K[5];

    Eigen::Matrix4f P = Eigen::Matrix4f::Zero();
    P(0, 0) = 2.f * fx / static_cast<float>(w);
    P(1, 1) = 2.f * fy / static_cast<float>(h);
    P(0, 2) = 1.f - 2.f * cx / static_cast<float>(w);
    P(1, 2) = 2.f * cy / static_cast<float>(h) - 1.f;
    P(2, 2) = -(far_val + near_val) / (far_val - near_val);
    P(2, 3) = -2.f * far_val * near_val / (far_val - near_val);
    P(3, 2) = -1.f;
    return P;
}

void Renderer::render_batch_impl(const std::vector<Eigen::Matrix4f> &poses, const std::array<float, 9> &K,
                                 int src_width, int src_height, const std::vector<cv::Mat> *tf_to_crops,
                                 std::vector<cv::Mat> &rgb_out, std::vector<cv::Mat> &xyz_out) {
    make_current();
    rgb_out.clear();
    xyz_out.clear();
    rgb_out.reserve(poses.size());
    xyz_out.reserve(poses.size());
    if (tf_to_crops != nullptr && tf_to_crops->size() != poses.size()) {
        throw std::invalid_argument("render_batch_crops: transform count mismatch");
    }

    const Eigen::Matrix4f proj = make_projection(K, src_width, src_height);
    glUseProgram_fp(shader_program_);

    const int loc_mv = glGetUniformLocation_fp(shader_program_, "uMV");
    const int loc_mv_gl = glGetUniformLocation_fp(shader_program_, "uMVgl");
    const int loc_p = glGetUniformLocation_fp(shader_program_, "uP");
    const int loc_crop = glGetUniformLocation_fp(shader_program_, "uCrop");

    glUniformMatrix4fv_fp(loc_p, 1, GL_FALSE, proj.data());

    glBindFramebuffer_fp(GL_FRAMEBUFFER, fbo_);
    glBindVertexArray_fp(vao_);
    if (texture_id_ != 0u) {
        glBindTexture(GL_TEXTURE_2D, texture_id_);
    }

    const Eigen::Matrix4f cv_to_gl = (Eigen::Matrix4f() << 1.f, 0.f, 0.f, 0.f, //
                                      0.f, -1.f, 0.f, 0.f,                     //
                                      0.f, 0.f, -1.f, 0.f,                     //
                                      0.f, 0.f, 0.f, 1.f)
                                         .finished();
    const Eigen::Matrix4f identity = Eigen::Matrix4f::Identity();

    for (size_t i = 0; i < poses.size(); ++i) {
        glClearColor(0.f, 0.f, 0.f, 1.f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        Eigen::Matrix4f crop = identity;
        if (tf_to_crops != nullptr) {
            const cv::Mat &tf = (*tf_to_crops)[i];
            cv::Mat inv;
            cv::invert(tf, inv);
            const auto apply = [&](double x, double y) -> cv::Point2d {
                return {inv.at<double>(0, 0) * x + inv.at<double>(0, 1) * y + inv.at<double>(0, 2),
                        inv.at<double>(1, 0) * x + inv.at<double>(1, 1) * y + inv.at<double>(1, 2)};
            };
            const cv::Point2d p0 = apply(0.0, 0.0);
            const cv::Point2d p1 = apply(static_cast<double>(width_ - 1), static_cast<double>(height_ - 1));
            const float l = static_cast<float>(std::min(p0.x, p1.x));
            const float r = static_cast<float>(std::max(p0.x, p1.x));
            const float vtop = static_cast<float>(std::min(p0.y, p1.y));
            const float vbot = static_cast<float>(std::max(p0.y, p1.y));
            const float w = static_cast<float>(src_width);
            const float h = static_cast<float>(src_height);
            const float t = h - vtop;
            const float b = h - vbot;
            const float sx = w / std::max(r - l, 1.f);
            const float tx = (w - r - l) / std::max(r - l, 1.f);
            const float sy = h / std::max(t - b, 1.f);
            const float ty = (h - t - b) / std::max(t - b, 1.f);
            crop = Eigen::Matrix4f::Identity();
            crop(0, 0) = sx;
            crop(0, 3) = tx;
            crop(1, 1) = sy;
            crop(1, 3) = ty;
        }
        const Eigen::Matrix4f &pose = poses[i];
        const Eigen::Matrix4f mv_gl = cv_to_gl * pose;
        glUniformMatrix4fv_fp(loc_mv, 1, GL_FALSE, pose.data());
        glUniformMatrix4fv_fp(loc_mv_gl, 1, GL_FALSE, mv_gl.data());
        glUniformMatrix4fv_fp(loc_crop, 1, GL_FALSE, crop.data());

        glDrawElements(GL_TRIANGLES, n_indices_, GL_UNSIGNED_INT, nullptr);

        cv::Mat rgb(height_, width_, CV_8UC3);
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        glReadPixels(0, 0, width_, height_, GL_RGB, GL_UNSIGNED_BYTE, rgb.data);
        cv::flip(rgb, rgb, 0);
        rgb_out.push_back(std::move(rgb));

        cv::Mat xyz(height_, width_, CV_32FC3);
        glReadBuffer(GL_COLOR_ATTACHMENT1);
        glReadPixels(0, 0, width_, height_, GL_RGB, GL_FLOAT, xyz.data);
        cv::flip(xyz, xyz, 0);
        xyz_out.push_back(std::move(xyz));
    }

    glBindVertexArray_fp(0);
    glBindFramebuffer_fp(GL_FRAMEBUFFER, 0);
}

void Renderer::render_batch(const std::vector<Eigen::Matrix4f> &poses, const std::array<float, 9> &K,
                            std::vector<cv::Mat> &rgb_out, std::vector<cv::Mat> &xyz_out) {
    render_batch_impl(poses, K, width_, height_, nullptr, rgb_out, xyz_out);
}

void Renderer::render_batch_crops(const std::vector<Eigen::Matrix4f> &poses, const std::array<float, 9> &K,
                                  int src_width, int src_height, const std::vector<cv::Mat> &tf_to_crops,
                                  std::vector<cv::Mat> &rgb_out, std::vector<cv::Mat> &xyz_out) {
    render_batch_impl(poses, K, src_width, src_height, &tf_to_crops, rgb_out, xyz_out);
}

void Renderer::destroy() {
    make_current();
    if (shader_program_ != 0u) {
        glDeleteProgram_fp(shader_program_);
    }
    if (vao_ != 0u) {
        glDeleteVertexArrays_fp(1, &vao_);
    }
    if (vbo_pos_ != 0u) {
        glDeleteBuffers_fp(1, &vbo_pos_);
    }
    if (vbo_norm_ != 0u) {
        glDeleteBuffers_fp(1, &vbo_norm_);
    }
    if (vbo_uv_ != 0u) {
        glDeleteBuffers_fp(1, &vbo_uv_);
    }
    if (ibo_ != 0u) {
        glDeleteBuffers_fp(1, &ibo_);
    }
    if (texture_id_ != 0u) {
        glDeleteTextures(1, &texture_id_);
    }
    if (fbo_ != 0u) {
        glDeleteFramebuffers_fp(1, &fbo_);
    }
    if (rbo_color_ != 0u) {
        glDeleteRenderbuffers_fp(1, &rbo_color_);
    }
    if (rbo_xyz_ != 0u) {
        glDeleteRenderbuffers_fp(1, &rbo_xyz_);
    }
    if (rbo_depth_ != 0u) {
        glDeleteRenderbuffers_fp(1, &rbo_depth_);
    }
    if (egl_display_ != nullptr) {
        auto *disp = static_cast<EGLDisplay>(egl_display_);
        eglMakeCurrent(disp, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (egl_context_ != nullptr) {
            eglDestroyContext(disp, static_cast<EGLContext>(egl_context_));
        }
        if (egl_surface_ != nullptr) {
            eglDestroySurface(disp, static_cast<EGLSurface>(egl_surface_));
        }
        eglTerminate(disp);
    }
}

} // namespace foundationpose
