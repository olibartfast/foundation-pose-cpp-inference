#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace foundationpose {

struct Mesh {
    std::vector<Eigen::Vector3f> vertices;
    std::vector<Eigen::Vector3f> normals;
    std::vector<Eigen::Vector2f> uvs;
    std::vector<uint32_t> indices; // triangles (3 indices per face)

    // Optional diffuse texture (RGB8, row-major, top row first).
    std::vector<uint8_t> texture_rgb;
    int texture_width{0};
    int texture_height{0};

    // Computed properties
    Eigen::Vector3f center{0.f, 0.f, 0.f};   // bounding-box midpoint (mesh is shifted to origin)
    Eigen::Vector3f bbox_min{0.f, 0.f, 0.f}; // original-coordinate bounding box
    Eigen::Vector3f bbox_max{0.f, 0.f, 0.f};
    float diameter{0.f};
    float vox_size{0.f};

    [[nodiscard]] bool has_texture() const noexcept {
        return texture_width > 0 && texture_height > 0 && !texture_rgb.empty();
    }
};

/**
 * Load a mesh from an OBJ or PLY file via Assimp.
 * The mesh is centered at its bounding-box midpoint and the offset is stored in mesh.center.
 */
Mesh load_mesh(const std::filesystem::path &path);

/**
 * Compute the diameter of the mesh (max pairwise distance). Matches upstream
 * FoundationPose's n_sample=10000: all vertices for meshes up to 10k vertices,
 * deterministic sampling above that.
 */
float compute_mesh_diameter(const std::vector<Eigen::Vector3f> &vertices, int n_sample = 10000);

/**
 * Voxel-downsample vertices (returns subset of vertices).
 */
std::vector<Eigen::Vector3f> voxel_downsample(const std::vector<Eigen::Vector3f> &vertices, float vox_size);

} // namespace foundationpose
