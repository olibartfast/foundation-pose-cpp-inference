#include <pose/rotation_grid.hpp>

#include <foundationpose/config.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <opencv2/opencv.hpp>

namespace foundationpose {

// ---------------------------------------------------------------------------
// Icosphere vertex generation
// ---------------------------------------------------------------------------
// Subdivides an icosahedron once to produce ~42 evenly-distributed directions.

static std::vector<Eigen::Vector3f> icosahedron_vertices() {
    const float t = (1.f + std::sqrt(5.f)) / 2.f;
    std::vector<Eigen::Vector3f> verts{
        {-1, t, 0},  {1, t, 0},  {-1, -t, 0}, {1, -t, 0}, {0, -1, t},  {0, 1, t},
        {0, -1, -t}, {0, 1, -t}, {t, 0, -1},  {t, 0, 1},  {-t, 0, -1}, {-t, 0, 1},
    };
    for (auto &v : verts) {
        v.normalize();
    }
    return verts;
}

static std::vector<Eigen::Vector3f> subdivide_icosphere(const std::vector<Eigen::Vector3f> &verts, int /*n_target*/) {
    // One subdivision of the icosahedron faces gives ~162 points.
    // For n_views=40 we just return the base icosahedron vertices (12 + edges midpoints = 42).
    // Simple midpoint subdivision:
    static const std::array<std::array<int, 3>, 20> faces{{
        {0, 11, 5},  {0, 5, 1},  {0, 1, 7},  {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8},  {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
        {3, 8, 9},   {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},   {9, 8, 1},
    }};

    std::vector<Eigen::Vector3f> result = verts;
    for (const auto &f : faces) {
        for (int i = 0; i < 3; ++i) {
            Eigen::Vector3f mid = (verts[static_cast<size_t>(f[i])] + verts[static_cast<size_t>(f[(i + 1) % 3])]) / 2.f;
            mid.normalize();
            result.push_back(mid);
        }
    }
    // Deduplicate (approximate)
    std::vector<Eigen::Vector3f> deduped;
    deduped.reserve(result.size());
    for (const auto &v : result) {
        bool dup = false;
        for (const auto &d : deduped) {
            if ((v - d).norm() < 1e-4f) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            deduped.push_back(v);
        }
    }
    return deduped;
}

// Build a camera-in-object frame from a direction vector, matching upstream
// sample_views_icosphere (up = +Z, x = up × z, fallback x = +X).
static Eigen::Matrix4f look_at(const Eigen::Vector3f &direction) {
    const Eigen::Vector3f z = -direction.normalized();
    const Eigen::Vector3f up{0.f, 0.f, 1.f};
    Eigen::Vector3f x = up.cross(z);
    if (x.squaredNorm() < 1e-8f) {
        x = {1.f, 0.f, 0.f};
    }
    x.normalize();
    const Eigen::Vector3f y = z.cross(x).normalized();

    Eigen::Matrix4f m = Eigen::Matrix4f::Identity();
    m.col(0).head<3>() = x;
    m.col(1).head<3>() = y;
    m.col(2).head<3>() = z;
    return m;
}

std::vector<Eigen::Matrix4f> sample_views_icosphere(int n_views) {
    auto base_verts = icosahedron_vertices();
    auto verts = subdivide_icosphere(base_verts, n_views);

    // Take the first n_views directions
    std::vector<Eigen::Matrix4f> cam_in_obs;
    cam_in_obs.reserve(static_cast<size_t>(n_views));
    for (int i = 0; i < n_views && i < static_cast<int>(verts.size()); ++i) {
        cam_in_obs.push_back(look_at(verts[static_cast<size_t>(i)]));
    }
    return cam_in_obs;
}

static float rotation_geodesic_distance(const Eigen::Matrix3f &r1, const Eigen::Matrix3f &r2) {
    float cos = ((r1 * r2.transpose()).trace() - 1.f) / 2.f;
    cos = std::max(std::min(cos, 1.f), -1.f);
    return std::acos(cos);
}

std::vector<Eigen::Matrix4f> cluster_poses(const std::vector<Eigen::Matrix4f> &poses_in, float angle_diff_deg,
                                           float dist_diff, const std::vector<Eigen::Matrix4f> &symmetry_tfs) {
    std::vector<Eigen::Matrix4f> poses_out;
    if (poses_in.empty()) {
        return poses_out;
    }
    poses_out.push_back(poses_in[0]);
    const float radian_thres = angle_diff_deg / 180.f * std::numbers::pi_v<float>;

    std::vector<Eigen::Matrix4f> syms;
    syms.push_back(Eigen::Matrix4f::Identity());
    syms.insert(syms.end(), symmetry_tfs.begin(), symmetry_tfs.end());

    for (size_t i = 1; i < poses_in.size(); ++i) {
        bool is_new = true;
        const Eigen::Matrix4f &cur_pose = poses_in[i];
        for (const auto &cluster : poses_out) {
            const Eigen::Vector3f t0 = cluster.block<3, 1>(0, 3);
            const Eigen::Vector3f t1 = cur_pose.block<3, 1>(0, 3);
            if ((t0 - t1).norm() >= dist_diff) {
                continue;
            }
            for (const auto &tf : syms) {
                const Eigen::Matrix4f cur_pose_tmp = cur_pose * tf;
                const float rot_diff =
                    rotation_geodesic_distance(cur_pose_tmp.block<3, 3>(0, 0), cluster.block<3, 3>(0, 0));
                if (rot_diff < radian_thres) {
                    is_new = false;
                    break;
                }
            }
            if (!is_new) {
                break;
            }
        }
        if (is_new) {
            poses_out.push_back(cur_pose);
        }
    }
    return poses_out;
}

std::vector<Eigen::Matrix4f> make_rotation_grid(int min_n_views, int inplane_step,
                                                const std::vector<Eigen::Matrix4f> &symmetry_tfs) {
    auto cam_in_obs = sample_views_icosphere(min_n_views);

    std::vector<Eigen::Matrix4f> rot_grid;
    rot_grid.reserve(static_cast<size_t>(min_n_views * (360 / inplane_step)));

    for (const auto &cam_in_ob : cam_in_obs) {
        for (int deg = 0; deg < 360; deg += inplane_step) {
            const float angle = static_cast<float>(deg) * std::numbers::pi_v<float> / 180.f;
            Eigen::AngleAxisf inplane_rot(angle, Eigen::Vector3f::UnitZ());
            Eigen::Matrix4f R_inplane = Eigen::Matrix4f::Identity();
            R_inplane.topLeftCorner<3, 3>() = inplane_rot.toRotationMatrix();

            Eigen::Matrix4f cam_in_ob_rotated = cam_in_ob * R_inplane;
            // ob_in_cam = inverse of cam_in_ob
            rot_grid.push_back(cam_in_ob_rotated.inverse());
        }
    }
    return cluster_poses(rot_grid, 30.f, 99999.f, symmetry_tfs);
}

Eigen::Vector3f guess_translation(const cv::Mat &depth, const cv::Mat &mask, const std::array<float, 9> &K) {
    const float fx = K[0];
    const float fy = K[4];
    const float cx = K[2];
    const float cy = K[5];

    std::vector<float> valid_depths;
    int u_min = std::numeric_limits<int>::max();
    int u_max = std::numeric_limits<int>::lowest();
    int v_min = std::numeric_limits<int>::max();
    int v_max = std::numeric_limits<int>::lowest();

    for (int v = 0; v < depth.rows; ++v) {
        for (int u = 0; u < depth.cols; ++u) {
            const float m = (mask.depth() == CV_8U) ? static_cast<float>(mask.at<uint8_t>(v, u)) : mask.at<float>(v, u);
            if (m > 0.f) {
                u_min = std::min(u_min, u);
                u_max = std::max(u_max, u);
                v_min = std::min(v_min, v);
                v_max = std::max(v_max, v);
                const float d = depth.at<float>(v, u);
                if (d >= 0.001f) {
                    valid_depths.push_back(d);
                }
            }
        }
    }

    if (valid_depths.empty() || u_min > u_max || v_min > v_max) {
        return Eigen::Vector3f::Zero();
    }

    std::sort(valid_depths.begin(), valid_depths.end());
    const float zc = valid_depths[valid_depths.size() / 2];
    const float uc = (static_cast<float>(u_min) + static_cast<float>(u_max)) / 2.f;
    const float vc = (static_cast<float>(v_min) + static_cast<float>(v_max)) / 2.f;

    return {(uc - cx) * zc / fx, (vc - cy) * zc / fy, zc};
}

Eigen::Matrix3f so3_exp_map(const Eigen::Vector3f &axis_angle) {
    const float angle = axis_angle.norm();
    if (angle < 1e-6f) {
        return Eigen::Matrix3f::Identity();
    }
    return Eigen::AngleAxisf(angle, axis_angle / angle).toRotationMatrix();
}

Eigen::Vector3f decode_translation_delta(const Eigen::Vector3f &raw, const std::array<float, 3> &trans_normalizer,
                                         bool normalize_xyz, float mesh_diameter) {
    if (normalize_xyz) {
        return raw * (mesh_diameter / 2.f);
    }
    return {std::tanh(raw.x()) * trans_normalizer[0], std::tanh(raw.y()) * trans_normalizer[1],
            std::tanh(raw.z()) * trans_normalizer[2]};
}

std::vector<Eigen::Matrix4f> egocentric_delta_pose_to_pose(const std::vector<Eigen::Matrix4f> &poses,
                                                           const std::vector<Eigen::Vector3f> &trans_deltas,
                                                           const std::vector<Eigen::Matrix3f> &rot_mat_deltas) {
    std::vector<Eigen::Matrix4f> result;
    result.reserve(poses.size());

    for (size_t i = 0; i < poses.size(); ++i) {
        Eigen::Matrix4f out = Eigen::Matrix4f::Identity();
        out.topLeftCorner<3, 3>() = rot_mat_deltas[i] * poses[i].topLeftCorner<3, 3>();
        out.topRightCorner<3, 1>() = poses[i].topRightCorner<3, 1>() + trans_deltas[i];
        result.push_back(out);
    }
    return result;
}

} // namespace foundationpose
