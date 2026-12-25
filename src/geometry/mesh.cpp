#include <foundationpose/mesh.hpp>

#include <algorithm>
#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>
#include <cmath>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace foundationpose {

static void load_mesh_texture(const aiScene *scene, const aiMesh *ai_mesh, const std::filesystem::path &mesh_path,
                              Mesh &mesh) {
    if (mesh.has_texture() || ai_mesh->mMaterialIndex >= scene->mNumMaterials) {
        return;
    }
    const aiMaterial *material = scene->mMaterials[ai_mesh->mMaterialIndex];
    if (material == nullptr || material->GetTextureCount(aiTextureType_DIFFUSE) == 0) {
        return;
    }
    aiString tex_path;
    if (material->GetTexture(aiTextureType_DIFFUSE, 0, &tex_path) != AI_SUCCESS) {
        return;
    }

    cv::Mat image;
    if (const aiTexture *embedded = scene->GetEmbeddedTexture(tex_path.C_Str()); embedded != nullptr) {
        if (embedded->mHeight == 0) {
            cv::Mat encoded(1, static_cast<int>(embedded->mWidth), CV_8UC1, static_cast<void *>(embedded->pcData));
            image = cv::imdecode(encoded, cv::IMREAD_COLOR);
        } else {
            cv::Mat rgba(static_cast<int>(embedded->mHeight), static_cast<int>(embedded->mWidth), CV_8UC4,
                         static_cast<void *>(embedded->pcData));
            cv::cvtColor(rgba, image, cv::COLOR_RGBA2BGR);
        }
    } else {
        std::filesystem::path resolved(tex_path.C_Str());
        if (resolved.is_relative()) {
            resolved = mesh_path.parent_path() / resolved;
        }
        image = cv::imread(resolved.string(), cv::IMREAD_COLOR);
    }
    if (image.empty()) {
        return;
    }
    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
    mesh.texture_width = image.cols;
    mesh.texture_height = image.rows;
    mesh.texture_rgb.assign(image.data, image.data + image.total() * image.channels());
}

Mesh load_mesh(const std::filesystem::path &path) {
    Assimp::Importer importer;
    const aiScene *scene = importer.ReadFile(path.string(), aiProcess_Triangulate | aiProcess_GenNormals |
                                                                aiProcess_JoinIdenticalVertices | aiProcess_FlipUVs);

    if (scene == nullptr || (scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE) != 0u || scene->mRootNode == nullptr) {
        throw std::runtime_error("Failed to load mesh: " + std::string(importer.GetErrorString()));
    }

    Mesh mesh;

    for (unsigned int mi = 0; mi < scene->mNumMeshes; ++mi) {
        const aiMesh *ai_mesh = scene->mMeshes[mi];
        const auto base = static_cast<uint32_t>(mesh.vertices.size());

        for (unsigned int vi = 0; vi < ai_mesh->mNumVertices; ++vi) {
            const auto &v = ai_mesh->mVertices[vi];
            mesh.vertices.push_back({v.x, v.y, v.z});

            if (ai_mesh->HasNormals()) {
                const auto &n = ai_mesh->mNormals[vi];
                mesh.normals.push_back({n.x, n.y, n.z});
            }
            if (ai_mesh->HasTextureCoords(0)) {
                const auto &uv = ai_mesh->mTextureCoords[0][vi];
                mesh.uvs.push_back({uv.x, uv.y});
            }
        }
        load_mesh_texture(scene, ai_mesh, path, mesh);
        for (unsigned int fi = 0; fi < ai_mesh->mNumFaces; ++fi) {
            const auto &face = ai_mesh->mFaces[fi];
            for (unsigned int idx = 0; idx < face.mNumIndices; ++idx) {
                mesh.indices.push_back(base + face.mIndices[idx]);
            }
        }
    }

    if (mesh.vertices.empty()) {
        throw std::runtime_error("Mesh has no vertices: " + path.string());
    }

    // Compute bounding box and center
    Eigen::Vector3f min_xyz = mesh.vertices[0];
    Eigen::Vector3f max_xyz = mesh.vertices[0];
    for (const auto &v : mesh.vertices) {
        min_xyz = min_xyz.cwiseMin(v);
        max_xyz = max_xyz.cwiseMax(v);
    }
    mesh.center = (min_xyz + max_xyz) / 2.f;
    mesh.bbox_min = min_xyz;
    mesh.bbox_max = max_xyz;

    // Shift vertices to origin
    for (auto &v : mesh.vertices) {
        v -= mesh.center;
    }

    mesh.diameter = compute_mesh_diameter(mesh.vertices);
    mesh.vox_size = std::max(mesh.diameter / 20.f, 0.003f);

    return mesh;
}

float compute_mesh_diameter(const std::vector<Eigen::Vector3f> &vertices, int n_sample) {
    if (vertices.size() <= 2) {
        return 0.f;
    }

    std::mt19937 rng(42);
    const int n = std::min(n_sample, static_cast<int>(vertices.size()));
    std::vector<int> indices(vertices.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), rng);
    indices.resize(static_cast<size_t>(n));

    float max_dist = 0.f;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const float d =
                (vertices[static_cast<size_t>(indices[i])] - vertices[static_cast<size_t>(indices[j])]).norm();
            max_dist = std::max(max_dist, d);
        }
    }
    return max_dist;
}

std::vector<Eigen::Vector3f> voxel_downsample(const std::vector<Eigen::Vector3f> &vertices, float vox_size) {
    std::unordered_map<uint64_t, Eigen::Vector3f> grid;
    grid.reserve(vertices.size());

    auto key = [&](const Eigen::Vector3f &v) -> uint64_t {
        const int64_t ix = static_cast<int64_t>(std::floor(v.x() / vox_size));
        const int64_t iy = static_cast<int64_t>(std::floor(v.y() / vox_size));
        const int64_t iz = static_cast<int64_t>(std::floor(v.z() / vox_size));
        return static_cast<uint64_t>((ix & 0x1FFFFF) | ((iy & 0x1FFFFF) << 21) | ((iz & 0x1FFFFF) << 42));
    };

    for (const auto &v : vertices) {
        grid.emplace(key(v), v);
    }

    std::vector<Eigen::Vector3f> result;
    result.reserve(grid.size());
    for (const auto &[k, v] : grid) {
        result.push_back(v);
    }
    return result;
}

} // namespace foundationpose
