#pragma once

#include <Eigen/Core>
#include <filesystem>
#include <vector>

namespace foundationpose {

struct Mesh {
    std::vector<Eigen::Vector3f> vertices;
    std::vector<Eigen::Vector3f> normals;
    std::vector<Eigen::Vector2f> uvs;
    std::vector<uint32_t> indices; // triangles (3 indices per face)

    // Computed properties
    Eigen::Vector3f center{0.f, 0.f, 0.f}; // bounding-box midpoint (mesh is shifted to origin)
    float diameter{0.f};
    float vox_size{0.f};
};

/**
 * Load a mesh from an OBJ or PLY file via Assimp.
 * The mesh is centered at its bounding-box midpoint and the offset is stored in mesh.center.
 */
Mesh load_mesh(const std::filesystem::path &path);

/**
 * Compute the diameter of the mesh (max pairwise distance, estimated by sampling).
 */
float compute_mesh_diameter(const std::vector<Eigen::Vector3f> &vertices, int n_sample = 1000);

/**
 * Voxel-downsample vertices (returns subset of vertices).
 */
std::vector<Eigen::Vector3f> voxel_downsample(const std::vector<Eigen::Vector3f> &vertices,
                                               float vox_size);

} // namespace foundationpose
