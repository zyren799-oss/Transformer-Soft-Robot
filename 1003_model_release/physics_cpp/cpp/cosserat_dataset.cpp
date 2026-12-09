#include <Eigen/Core>
#include <Eigen/Dense>
#include <unsupported/Eigen/NonLinearOptimization>
#include <unsupported/Eigen/NumericalDiff>

#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>

#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::VectorXd;

namespace {

constexpr int kSegments = 10;
constexpr int kDisks = kSegments + 1;
constexpr int kUnknowns = 6 * kSegments + 1;
constexpr int kCsvColumns = 90;
constexpr double kPi = 3.141592653589793238462643383279502884;

using CommandAngles = std::array<double, kDisks>;
using CsvRow = std::array<double, kCsvColumns>;
using StateVector = Eigen::Matrix<double, kUnknowns, 1>;
using ResidualVector = Eigen::Matrix<double, kUnknowns, 1>;

struct Parameters {
    double segment_length_m = 0.027;
    double young_modulus_pa = 50.0e9;
    double poisson_ratio = 0.30;
    double backbone_radius_m = 0.0005;
    double tendon_routing_radius_m = 0.008;
    double tendon_stiffness_n_per_m = 4500.0;
    double moving_disk_mass_kg = 0.002;
    double gravity_m_per_s2 = 9.81;
    double tendon_rest_azimuth_rad = 0.0;
};

struct SolverOptions {
    int integration_steps_per_segment = 4;
    double fallback_pull_step_m = 0.002;
    double fallback_angle_step_rad = 15.0 * kPi / 180.0;
    double residual_tolerance = 1.0e-4;
    double root_xtol = 1.0e-11;
    int max_function_evaluations = 20000;
};

struct CliOptions {
    fs::path config = "cosserat_forward_kinematics/default_parameters.json";
    fs::path output;
    fs::path commands_csv;
    std::size_t samples = 100000;
    double lact_min_m = 0.0;
    double lact_max_m = 0.04;
    double angle_min_deg = -180.0;
    double angle_max_deg = 180.0;
    double tendon_azimuth_deg = 0.0;
    std::uint64_t seed = 20260314;
    int threads = 24;
};

struct ForwardData {
    std::array<Vector3d, kDisks> positions;
    std::array<Matrix3d, kDisks> rotations;
    std::array<Vector3d, kDisks> tendon_points;
    std::array<Vector3d, kSegments> v_start;
    std::array<Vector3d, kSegments> u_start;
    std::array<Vector3d, kSegments> v_end;
    std::array<Vector3d, kSegments> u_end;
};

struct SolveResult {
    StateVector state = StateVector::Zero();
    double residual_norm = std::numeric_limits<double>::infinity();
    double tension_n = std::numeric_limits<double>::quiet_NaN();
    bool success = false;
    int status = 0;
};

struct SampleDiagnostics {
    bool success = false;
    double rotated_residual = std::numeric_limits<double>::infinity();
    double static_residual = std::numeric_limits<double>::infinity();
    double rotated_tension = std::numeric_limits<double>::quiet_NaN();
    double static_tension = std::numeric_limits<double>::quiet_NaN();
};

double deg2rad(double degrees) { return degrees * kPi / 180.0; }

Matrix3d hat(const Vector3d& w) {
    Matrix3d result;
    result << 0.0, -w.z(), w.y(), w.z(), 0.0, -w.x(), -w.y(), w.x(), 0.0;
    return result;
}

std::string format_eta(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) return "--:--:--";
    const auto total = static_cast<long long>(std::llround(seconds));
    const auto hours = total / 3600;
    const auto minutes = (total % 3600) / 60;
    const auto secs = total % 60;
    std::ostringstream stream;
    stream << std::setfill('0') << std::setw(2) << hours << ':' << std::setw(2)
           << minutes << ':' << std::setw(2) << secs;
    return stream.str();
}

template <typename T>
T json_value(const boost::property_tree::ptree& tree, const std::string& key,
             const T& fallback) {
    return tree.get<T>(key, fallback);
}

void load_config(const fs::path& path, Parameters& p, SolverOptions& s) {
    boost::property_tree::ptree tree;
    boost::property_tree::read_json(path.string(), tree);
    const int n = json_value<int>(tree, "physical_parameters.n_actuated_disks", 10);
    if (n != kSegments) {
        throw std::runtime_error("C++ generator currently requires exactly 10 segments");
    }
    p.segment_length_m = json_value<double>(
        tree, "physical_parameters.segment_length_m", p.segment_length_m);
    p.young_modulus_pa = json_value<double>(
        tree, "physical_parameters.young_modulus_pa", p.young_modulus_pa);
    p.poisson_ratio = json_value<double>(
        tree, "physical_parameters.poisson_ratio", p.poisson_ratio);
    p.backbone_radius_m = json_value<double>(
        tree, "physical_parameters.backbone_radius_m", p.backbone_radius_m);
    p.tendon_routing_radius_m = json_value<double>(
        tree, "physical_parameters.tendon_routing_radius_m", p.tendon_routing_radius_m);
    p.tendon_stiffness_n_per_m = json_value<double>(
        tree, "physical_parameters.tendon_stiffness_n_per_m",
        p.tendon_stiffness_n_per_m);
    p.moving_disk_mass_kg = json_value<double>(
        tree, "physical_parameters.moving_disk_mass_kg", p.moving_disk_mass_kg);
    p.gravity_m_per_s2 = json_value<double>(
        tree, "physical_parameters.gravity_m_per_s2", p.gravity_m_per_s2);
    p.tendon_rest_azimuth_rad = json_value<double>(
        tree, "physical_parameters.tendon_rest_azimuth_rad",
        p.tendon_rest_azimuth_rad);

    s.integration_steps_per_segment = json_value<int>(
        tree, "solver_options.integration_steps_per_segment",
        s.integration_steps_per_segment);
    s.fallback_pull_step_m = json_value<double>(
        tree, "solver_options.pull_continuation_step_m", s.fallback_pull_step_m);
    s.fallback_angle_step_rad = json_value<double>(
        tree, "solver_options.angle_continuation_step_rad",
        s.fallback_angle_step_rad);
    s.residual_tolerance = json_value<double>(
        tree, "solver_options.residual_tolerance", s.residual_tolerance);
    s.root_xtol =
        json_value<double>(tree, "solver_options.root_xtol", s.root_xtol);
    s.max_function_evaluations = json_value<int>(
        tree, "solver_options.max_function_evaluations",
        s.max_function_evaluations);
}

void validate(const Parameters& p, const SolverOptions& s) {
    if (!(p.segment_length_m > 0.0 && p.young_modulus_pa > 0.0 &&
          p.backbone_radius_m > 0.0 && p.tendon_routing_radius_m > 0.0 &&
          p.tendon_stiffness_n_per_m > 0.0 && p.moving_disk_mass_kg > 0.0 &&
          p.gravity_m_per_s2 >= 0.0)) {
        throw std::runtime_error("invalid physical parameter in JSON configuration");
    }
    if (!(p.poisson_ratio > -1.0 && p.poisson_ratio < 0.5)) {
        throw std::runtime_error("poisson_ratio must lie in (-1, 0.5)");
    }
    if (s.integration_steps_per_segment < 1 || s.fallback_pull_step_m <= 0.0 ||
        s.fallback_angle_step_rad <= 0.0 || s.residual_tolerance <= 0.0) {
        throw std::runtime_error("invalid solver option in JSON configuration");
    }
}

class CosseratModel {
   public:
    CosseratModel(Parameters parameters, SolverOptions options)
        : p_(std::move(parameters)), s_(std::move(options)) {
        const double radius = p_.backbone_radius_m;
        const double area = kPi * radius * radius;
        const double area_moment = kPi * std::pow(radius, 4) / 4.0;
        const double polar_moment = kPi * std::pow(radius, 4) / 2.0;
        const double shear_modulus =
            p_.young_modulus_pa / (2.0 * (1.0 + p_.poisson_ratio));
        kse_ << shear_modulus * area, shear_modulus * area,
            p_.young_modulus_pa * area;
        kbt_ << p_.young_modulus_pa * area_moment,
            p_.young_modulus_pa * area_moment, shear_modulus * polar_moment;
        inv_kse_ = kse_.cwiseInverse();
        inv_kbt_ = kbt_.cwiseInverse();
        force_scale_ =
            std::max(p_.moving_disk_mass_kg * p_.gravity_m_per_s2, 1.0e-9);
        moment_scale_ = force_scale_ * p_.segment_length_m;
        length_scale_ = p_.segment_length_m * 1.0e-2;
        reference_tendon_length_ = kSegments * p_.segment_length_m;
    }

    const SolverOptions& solver_options() const { return s_; }

    StateVector straight_state() const {
        StateVector state = StateVector::Zero();
        for (int segment = 0; segment < kSegments; ++segment) {
            state(6 * segment + 2) = 1.0;
        }
        return state;
    }

    ForwardData forward_pass(const StateVector& x,
                             const CommandAngles& angles) const {
        ForwardData data;
        for (auto& value : data.positions) value.setZero();
        for (auto& value : data.rotations) value.setZero();
        for (auto& value : data.tendon_points) value.setZero();
        data.rotations[0].setIdentity();
        for (int i = 0; i < kSegments; ++i) {
            data.v_start[i] = x.segment<3>(6 * i);
            data.u_start[i] = x.segment<3>(6 * i + 3);
        }

        Eigen::Matrix<double, 18, 1> state;
        state.setZero();
        Eigen::Map<Matrix3d>(state.data() + 3).setIdentity();
        state.segment<3>(12) = data.v_start[0];
        state.segment<3>(15) = data.u_start[0];
        for (int segment = 0; segment < kSegments; ++segment) {
            state.segment<3>(12) = data.v_start[segment];
            state.segment<3>(15) = data.u_start[segment];
            state = integrate_segment(state);
            data.positions[segment + 1] = state.segment<3>(0);
            data.rotations[segment + 1] =
                Eigen::Map<const Matrix3d>(state.data() + 3);
            data.v_end[segment] = state.segment<3>(12);
            data.u_end[segment] = state.segment<3>(15);
        }

        for (int disk = 0; disk < kDisks; ++disk) {
            const double a = p_.tendon_rest_azimuth_rad + angles[disk];
            const Vector3d offset(p_.tendon_routing_radius_m * std::cos(a),
                                  p_.tendon_routing_radius_m * std::sin(a), 0.0);
            data.tendon_points[disk] =
                data.positions[disk] + data.rotations[disk] * offset;
        }
        return data;
    }

    ResidualVector residual(const StateVector& x, const CommandAngles& angles,
                            double effective_pull_m) const {
        const ForwardData data = forward_pass(x, angles);
        const double tension = x(kUnknowns - 1);
        ResidualVector result = ResidualVector::Zero();
        const Vector3d rest_v(0.0, 0.0, 1.0);

        for (int disk = 1; disk < kDisks; ++disk) {
            const Matrix3d& rotation = data.rotations[disk];
            const Vector3d force_in = rotation *
                (kse_.asDiagonal() * (data.v_end[disk - 1] - rest_v));
            const Vector3d moment_in =
                rotation * (kbt_.asDiagonal() * data.u_end[disk - 1]);
            Vector3d force_out = Vector3d::Zero();
            Vector3d moment_out = Vector3d::Zero();
            if (disk < kSegments) {
                force_out = rotation *
                    (kse_.asDiagonal() * (data.v_start[disk] - rest_v));
                moment_out =
                    rotation * (kbt_.asDiagonal() * data.u_start[disk]);
            }

            Vector3d tendon_force = Vector3d::Zero();
            Vector3d direction =
                data.tendon_points[disk - 1] - data.tendon_points[disk];
            double norm = direction.norm();
            if (norm > 1.0e-12) tendon_force += tension * direction / norm;
            if (disk < kSegments) {
                direction =
                    data.tendon_points[disk + 1] - data.tendon_points[disk];
                norm = direction.norm();
                if (norm > 1.0e-12) tendon_force += tension * direction / norm;
            }
            const Vector3d tendon_moment =
                (data.tendon_points[disk] - data.positions[disk])
                    .cross(tendon_force);
            const Vector3d gravity_force(
                0.0, 0.0, p_.moving_disk_mass_kg * p_.gravity_m_per_s2);
            const int start = 6 * (disk - 1);
            result.segment<3>(start) =
                (force_in - force_out - tendon_force - gravity_force) /
                force_scale_;
            result.segment<3>(start + 3) =
                (moment_in - moment_out - tendon_moment) / moment_scale_;
        }

        double routed_length = 0.0;
        for (int disk = 0; disk < kSegments; ++disk) {
            routed_length +=
                (data.tendon_points[disk + 1] - data.tendon_points[disk]).norm();
        }
        const double tendon_extension =
            tension / p_.tendon_stiffness_n_per_m;
        result(kUnknowns - 1) =
            (routed_length -
             (reference_tendon_length_ - effective_pull_m + tendon_extension)) /
            length_scale_;
        return result;
    }

   private:
    Eigen::Matrix<double, 18, 1> rhs(
        const Eigen::Matrix<double, 18, 1>& state) const {
        Eigen::Matrix<double, 18, 1> derivative;
        derivative.setZero();
        const Eigen::Map<const Matrix3d> rotation(state.data() + 3);
        const Vector3d v = state.segment<3>(12);
        const Vector3d u = state.segment<3>(15);
        const Vector3d q =
            kse_.cwiseProduct(v - Vector3d(0.0, 0.0, 1.0));
        derivative.segment<3>(0) = rotation * v;
        Eigen::Map<Matrix3d>(derivative.data() + 3) = rotation * hat(u);
        derivative.segment<3>(12) =
            -inv_kse_.cwiseProduct(u.cross(q));
        derivative.segment<3>(15) = -inv_kbt_.cwiseProduct(
            u.cross(kbt_.cwiseProduct(u)) + v.cross(q));
        return derivative;
    }

    Eigen::Matrix<double, 18, 1> integrate_segment(
        Eigen::Matrix<double, 18, 1> state) const {
        const double h =
            p_.segment_length_m / s_.integration_steps_per_segment;
        for (int step = 0; step < s_.integration_steps_per_segment; ++step) {
            const auto k1 = rhs(state);
            const auto k2 = rhs(state + 0.5 * h * k1);
            const auto k3 = rhs(state + 0.5 * h * k2);
            const auto k4 = rhs(state + h * k3);
            state += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        return state;
    }

    Parameters p_;
    SolverOptions s_;
    Vector3d kse_;
    Vector3d kbt_;
    Vector3d inv_kse_;
    Vector3d inv_kbt_;
    double force_scale_ = 1.0;
    double moment_scale_ = 1.0;
    double length_scale_ = 1.0;
    double reference_tendon_length_ = 1.0;
};

template <typename ScalarT, int Inputs = Eigen::Dynamic, int Values = Eigen::Dynamic>
struct FunctorBase {
    using Scalar = ScalarT;
    using InputType = Eigen::Matrix<ScalarT, Inputs, 1>;
    using ValueType = Eigen::Matrix<ScalarT, Values, 1>;
    using JacobianType = Eigen::Matrix<ScalarT, Values, Inputs>;
    enum {
        InputsAtCompileTime = Inputs,
        ValuesAtCompileTime = Values
    };
    FunctorBase(int inputs, int values) : inputs_(inputs), values_(values) {}
    int inputs() const { return inputs_; }
    int values() const { return values_; }
    int inputs_;
    int values_;
};

struct ResidualFunctor : FunctorBase<double> {
    ResidualFunctor(const CosseratModel& model, const CommandAngles& angles,
                    double pull)
        : FunctorBase<double>(kUnknowns, kUnknowns),
          model_(model),
          angles_(angles),
          pull_(pull) {}

    int operator()(const VectorXd& input, VectorXd& output) const {
        const StateVector state = input;
        output = model_.residual(state, angles_, pull_);
        return 0;
    }

    const CosseratModel& model_;
    CommandAngles angles_;
    double pull_;
};

SolveResult solve_once(const CosseratModel& model, const CommandAngles& angles,
                       double pull, const StateVector& initial) {
    ResidualFunctor functor(model, angles, pull);
    const SolverOptions& options = model.solver_options();
    VectorXd dynamic_state = initial;
    Eigen::HybridNonLinearSolver<ResidualFunctor, double> hybrid(functor);
    hybrid.parameters.maxfev = options.max_function_evaluations;
    hybrid.parameters.xtol = options.root_xtol;
    hybrid.parameters.epsfcn = 0.0;
    auto status = hybrid.solveNumericalDiff(dynamic_state);
    SolveResult result;
    result.state = dynamic_state;
    result.residual_norm = model.residual(result.state, angles, pull).norm();
    result.tension_n = result.state(kUnknowns - 1);
    result.success = result.state.allFinite() && std::isfinite(result.residual_norm) &&
                     result.residual_norm < options.residual_tolerance;
    result.status = static_cast<int>(status);

    // Match the Python solver's second chance: hybrid first, then LM from the
    // best hybrid iterate.  Keep whichever result has the lower residual.
    if (!result.success) {
        Eigen::NumericalDiff<ResidualFunctor> numerical(functor);
        Eigen::LevenbergMarquardt<Eigen::NumericalDiff<ResidualFunctor>, double> lm(
            numerical);
        lm.parameters.maxfev = options.max_function_evaluations;
        lm.parameters.ftol = 1.0e-13;
        lm.parameters.xtol = 1.0e-13;
        lm.parameters.gtol = 0.0;
        lm.parameters.epsfcn = 0.0;
        VectorXd lm_state = dynamic_state;
        const auto lm_status = lm.minimize(lm_state);
        const StateVector candidate_state = lm_state;
        const double candidate_norm =
            model.residual(candidate_state, angles, pull).norm();
        if (std::isfinite(candidate_norm) && candidate_norm < result.residual_norm) {
            result.state = candidate_state;
            result.residual_norm = candidate_norm;
            result.tension_n = result.state(kUnknowns - 1);
            result.status = static_cast<int>(lm_status);
        }
        result.success = result.state.allFinite() &&
                         std::isfinite(result.residual_norm) &&
                         result.residual_norm < options.residual_tolerance;
    }
    return result;
}

double shortest_angle_delta(double target, double start) {
    return std::remainder(target - start, 2.0 * kPi);
}

SolveResult solve_with_fallback(
    const CosseratModel& model, const CommandAngles& target_angles,
    double target_pull, const StateVector& initial, const CommandAngles& start_angles,
    double start_pull) {
    SolveResult best = solve_once(model, target_angles, target_pull, initial);
    if (best.success) return best;

    const SolverOptions& options = model.solver_options();
    int steps = static_cast<int>(std::ceil(
        std::abs(target_pull - start_pull) / options.fallback_pull_step_m));
    for (int i = 0; i < kDisks; ++i) {
        steps = std::max(
            steps,
            static_cast<int>(std::ceil(
                std::abs(shortest_angle_delta(target_angles[i], start_angles[i])) /
                options.fallback_angle_step_rad)));
    }
    steps = std::max(1, steps);
    StateVector state = initial;
    SolveResult current;
    for (int step = 1; step <= steps; ++step) {
        const double fraction = static_cast<double>(step) / steps;
        CommandAngles angles{};
        for (int i = 0; i < kDisks; ++i) {
            angles[i] = start_angles[i] +
                        fraction * shortest_angle_delta(target_angles[i], start_angles[i]);
        }
        const double pull =
            start_pull + fraction * (target_pull - start_pull);
        current = solve_once(model, angles, pull, state);
        if (!current.success) {
            if (current.residual_norm < best.residual_norm) best = current;
            return best;
        }
        state = current.state;
    }
    return current.success ? current : best;
}

std::vector<std::string> legacy_header() {
    std::vector<std::string> header = {"SampleID", "Lact(m)"};
    for (int disk = 2; disk <= 11; ++disk) {
        header.push_back("Disk" + std::to_string(disk) + "_deg");
    }
    const std::array<std::string, 6> endpoints = {
        "Rot_EndX(cm)", "Rot_EndY(cm)", "Rot_EndZ(cm)",
        "Static_EndX(cm)", "Static_EndY(cm)", "Static_EndZ(cm)"};
    header.insert(header.end(), endpoints.begin(), endpoints.end());
    for (int disk = 0; disk < kDisks; ++disk) {
        for (char axis : {'X', 'Y', 'Z'}) {
            header.push_back("Rot_Disk" + std::to_string(disk) + "_" + axis +
                             "(cm)");
        }
    }
    for (int disk = 0; disk < kDisks; ++disk) {
        for (char axis : {'X', 'Y', 'Z'}) {
            header.push_back("Static_Disk" + std::to_string(disk) + "_" + axis +
                             "(cm)");
        }
    }
    const std::array<std::string, 6> orientations = {
        "Rot_EndDiskOriX", "Rot_EndDiskOriY", "Rot_EndDiskOriZ",
        "Static_EndDiskOriX", "Static_EndDiskOriY", "Static_EndDiskOriZ"};
    header.insert(header.end(), orientations.begin(), orientations.end());
    return header;
}

void fill_output(CsvRow& row, const ForwardData& rotated,
                 const ForwardData& stationary) {
    int cursor = 12;
    for (int axis = 0; axis < 3; ++axis) {
        row[cursor++] = 100.0 * rotated.positions.back()(axis);
    }
    for (int axis = 0; axis < 3; ++axis) {
        row[cursor++] = 100.0 * stationary.positions.back()(axis);
    }
    for (int disk = 0; disk < kDisks; ++disk) {
        for (int axis = 0; axis < 3; ++axis) {
            row[cursor++] = 100.0 * rotated.positions[disk](axis);
        }
    }
    for (int disk = 0; disk < kDisks; ++disk) {
        for (int axis = 0; axis < 3; ++axis) {
            row[cursor++] = 100.0 * stationary.positions[disk](axis);
        }
    }
    Vector3d rotated_axis = rotated.rotations.back().col(2).normalized();
    Vector3d static_axis = stationary.rotations.back().col(2).normalized();
    for (int axis = 0; axis < 3; ++axis) row[cursor++] = rotated_axis(axis);
    for (int axis = 0; axis < 3; ++axis) row[cursor++] = static_axis(axis);
    if (cursor != kCsvColumns) {
        throw std::runtime_error("internal CSV column count mismatch");
    }
}

void print_usage(const char* executable) {
    std::cout
        << "Usage: " << executable << " --output FILE [options]\n"
        << "  --samples N                 default 100000\n"
        << "  --lact-min-m X              default 0\n"
        << "  --lact-max-m X              default 0.04\n"
        << "  --angle-min-deg X           default -180\n"
        << "  --angle-max-deg X           default 180\n"
        << "  --tendon-azimuth-deg X      default 0 (XZ-plane baseline)\n"
        << "  --seed N                    default 20260314\n"
        << "  --threads N                 default 24\n"
        << "  --config FILE               physical/solver JSON\n";
    std::cout
        << "  --commands-csv FILE         use Lact and Disk2..11 from an existing CSV\n";
}

CliOptions parse_cli(int argc, char** argv) {
    CliOptions options;
    auto require_value = [&](int& index) -> std::string {
        if (index + 1 >= argc) {
            throw std::runtime_error(std::string("missing value after ") + argv[index]);
        }
        return argv[++index];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--output") {
            options.output = require_value(i);
        } else if (arg == "--commands-csv") {
            options.commands_csv = require_value(i);
        } else if (arg == "--config") {
            options.config = require_value(i);
        } else if (arg == "--samples") {
            options.samples = std::stoull(require_value(i));
        } else if (arg == "--lact-min-m") {
            options.lact_min_m = std::stod(require_value(i));
        } else if (arg == "--lact-max-m") {
            options.lact_max_m = std::stod(require_value(i));
        } else if (arg == "--angle-min-deg") {
            options.angle_min_deg = std::stod(require_value(i));
        } else if (arg == "--angle-max-deg") {
            options.angle_max_deg = std::stod(require_value(i));
        } else if (arg == "--tendon-azimuth-deg") {
            options.tendon_azimuth_deg = std::stod(require_value(i));
        } else if (arg == "--seed") {
            options.seed = std::stoull(require_value(i));
        } else if (arg == "--threads") {
            options.threads = std::stoi(require_value(i));
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (options.output.empty()) throw std::runtime_error("--output is required");
    if (options.samples == 0 || options.threads < 1) {
        throw std::runtime_error("samples and threads must be positive");
    }
    if (!(0.0 <= options.lact_min_m &&
          options.lact_min_m < options.lact_max_m)) {
        throw std::runtime_error("expected 0 <= lact-min < lact-max");
    }
    if (!(options.angle_min_deg < options.angle_max_deg)) {
        throw std::runtime_error("angle-min must be less than angle-max");
    }
    return options;
}

fs::path with_suffix(const fs::path& input, const std::string& suffix) {
    fs::path result = input;
    result.replace_extension(suffix);
    return result;
}

void write_csv(const fs::path& path, const std::vector<CsvRow>& rows) {
    fs::create_directories(path.parent_path());
    std::ofstream output(path);
    if (!output) throw std::runtime_error("cannot open output CSV: " + path.string());
    const auto header = legacy_header();
    if (header.size() != kCsvColumns) {
        throw std::runtime_error("legacy header is not 90 columns");
    }
    for (std::size_t i = 0; i < header.size(); ++i) {
        if (i) output << ',';
        output << header[i];
    }
    output << '\n' << std::setprecision(15);
    for (const auto& row : rows) {
        for (int column = 0; column < kCsvColumns; ++column) {
            if (column) output << ',';
            output << row[column];
        }
        output << '\n';
    }
}

void load_commands_csv(
    const fs::path& path, std::size_t limit, std::vector<double>& lact,
    std::vector<std::array<double, kSegments>>& angles_deg) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open commands CSV: " + path.string());
    std::string line;
    if (!std::getline(input, line) || line.find("SampleID,Lact(m),Disk2_deg") != 0) {
        throw std::runtime_error("commands CSV does not have the expected legacy header");
    }
    lact.clear();
    angles_deg.clear();
    while (lact.size() < limit && std::getline(input, line)) {
        if (line.empty() || line == "\r") continue;
        std::stringstream stream(line);
        std::string token;
        std::array<double, 12> values{};
        bool complete = true;
        for (int column = 0; column < 12; ++column) {
            if (!std::getline(stream, token, ',')) {
                complete = false;
                break;
            }
            values[column] = std::stod(token);
        }
        if (!complete) {
            throw std::runtime_error("short row in commands CSV near sample " +
                                     std::to_string(lact.size() + 1));
        }
        lact.push_back(values[1]);
        std::array<double, kSegments> angles{};
        for (int i = 0; i < kSegments; ++i) angles[i] = values[2 + i];
        angles_deg.push_back(angles);
    }
    if (lact.empty()) throw std::runtime_error("commands CSV contains no data rows");
}

void write_diagnostics(const fs::path& path,
                       const std::vector<SampleDiagnostics>& diagnostics) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("cannot open diagnostics CSV: " + path.string());
    }
    output << "SampleID,success,rotated_residual_norm,static_residual_norm,"
              "rotated_tension_n,static_tension_n\n";
    output << std::setprecision(15);
    for (std::size_t i = 0; i < diagnostics.size(); ++i) {
        const auto& d = diagnostics[i];
        output << i + 1 << ',' << (d.success ? 1 : 0) << ',' << d.rotated_residual
               << ',' << d.static_residual << ',' << d.rotated_tension << ','
               << d.static_tension << '\n';
    }
}

void write_metadata(const fs::path& path, const CliOptions& cli,
                    const Parameters& p, const SolverOptions& s,
                    std::size_t successes, double elapsed_seconds,
                    const fs::path& diagnostics_path) {
    std::ofstream output(path);
    if (!output) throw std::runtime_error("cannot open metadata JSON");
    output << std::setprecision(15);
    output << "{\n"
           << "  \"format\": \"Data_random_Lact_rotations_100000_1-compatible "
              "CSV\",\n"
           << "  \"implementation\": \"C++17 Eigen LM + OpenMP\",\n"
           << "  \"samples\": " << cli.samples << ",\n"
           << "  \"successful_rows\": " << successes << ",\n"
           << "  \"failed_rows\": " << cli.samples - successes << ",\n"
           << "  \"elapsed_seconds\": " << elapsed_seconds << ",\n"
           << "  \"threads\": " << cli.threads << ",\n"
           << "  \"seed\": " << cli.seed << ",\n"
           << "  \"sampling\": \""
           << (cli.commands_csv.empty() ? "independent uniform random"
                                        : "commands loaded from existing CSV")
           << "\",\n"
           << "  \"adjacent_angle_filter\": null,\n"
           << "  \"lact_is_effective_tendon_shortening\": true,\n"
           << "  \"lact_range_m\": [" << cli.lact_min_m << ", "
           << cli.lact_max_m << "],\n"
           << "  \"disk_angle_range_deg\": [" << cli.angle_min_deg << ", "
           << cli.angle_max_deg << "],\n"
           << "  \"tendon_azimuth_deg\": " << cli.tendon_azimuth_deg << ",\n"
           << "  \"diagnostics_file\": \""
           << diagnostics_path.filename().string() << "\",\n"
           << "  \"physical_parameters\": {\n"
           << "    \"segment_length_m\": " << p.segment_length_m << ",\n"
           << "    \"young_modulus_pa\": " << p.young_modulus_pa << ",\n"
           << "    \"poisson_ratio\": " << p.poisson_ratio << ",\n"
           << "    \"backbone_radius_m\": " << p.backbone_radius_m << ",\n"
           << "    \"tendon_routing_radius_m\": "
           << p.tendon_routing_radius_m << ",\n"
           << "    \"tendon_stiffness_n_per_m\": "
           << p.tendon_stiffness_n_per_m << ",\n"
           << "    \"moving_disk_mass_kg\": " << p.moving_disk_mass_kg << ",\n"
           << "    \"gravity_m_per_s2\": " << p.gravity_m_per_s2 << "\n"
           << "  },\n"
           << "  \"solver_options\": {\n"
           << "    \"integration_steps_per_segment\": "
           << s.integration_steps_per_segment << ",\n"
           << "    \"direct_warm_start_first\": true,\n"
           << "    \"fallback_pull_step_m\": " << s.fallback_pull_step_m
           << ",\n"
           << "    \"fallback_angle_step_rad\": "
           << s.fallback_angle_step_rad << ",\n"
           << "    \"residual_tolerance\": " << s.residual_tolerance << "\n"
           << "  }\n"
           << "}\n";
}

}  // namespace

#ifndef COSSERAT_DATASET_CORE_ONLY
int main(int argc, char** argv) {
    try {
        CliOptions cli = parse_cli(argc, argv);
        Parameters parameters;
        SolverOptions solver_options;
        load_config(cli.config, parameters, solver_options);
        parameters.tendon_rest_azimuth_rad = deg2rad(cli.tendon_azimuth_deg);
        validate(parameters, solver_options);
        const CosseratModel model(parameters, solver_options);

        std::vector<double> lact;
        std::vector<std::array<double, kSegments>> angles_deg;
        if (!cli.commands_csv.empty()) {
            load_commands_csv(cli.commands_csv, cli.samples, lact, angles_deg);
            cli.samples = lact.size();
            const auto lact_range = std::minmax_element(lact.begin(), lact.end());
            cli.lact_min_m = *lact_range.first;
            cli.lact_max_m = *lact_range.second;
            cli.angle_min_deg = std::numeric_limits<double>::infinity();
            cli.angle_max_deg = -std::numeric_limits<double>::infinity();
            for (const auto& row : angles_deg) {
                for (double value : row) {
                    cli.angle_min_deg = std::min(cli.angle_min_deg, value);
                    cli.angle_max_deg = std::max(cli.angle_max_deg, value);
                }
            }
        } else {
            lact.resize(cli.samples);
            angles_deg.resize(cli.samples);
            std::mt19937_64 generator(cli.seed);
            std::uniform_real_distribution<double> lact_distribution(
                cli.lact_min_m, cli.lact_max_m);
            std::uniform_real_distribution<double> angle_distribution(
                cli.angle_min_deg, cli.angle_max_deg);
            for (std::size_t i = 0; i < cli.samples; ++i) {
                lact[i] = lact_distribution(generator);
                for (double& angle : angles_deg[i]) {
                    angle = angle_distribution(generator);
                }
            }
        }

        std::vector<std::size_t> order(cli.samples);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return lact[a] < lact[b];
        });

        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<CsvRow> rows(cli.samples);
        for (auto& row : rows) row.fill(nan);
        std::vector<SampleDiagnostics> diagnostics(cli.samples);
        std::atomic<std::size_t> completed{0};
        std::atomic<bool> work_done{false};
        std::atomic<std::size_t> success_count{0};
        const auto start_time = std::chrono::steady_clock::now();

        std::cout << "[cosserat-cpp] starting " << cli.samples << " samples with "
                  << cli.threads << " OpenMP threads; Lact=[" << cli.lact_min_m
                  << ", " << cli.lact_max_m << "] m; angles=["
                  << cli.angle_min_deg << ", " << cli.angle_max_deg << "] deg\n";

        std::thread reporter([&]() {
            while (!work_done.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                const std::size_t count = completed.load(std::memory_order_relaxed);
                const double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start_time)
                                           .count();
                const double rate = count / std::max(elapsed, 1.0e-9);
                const double eta = rate > 0.0 ? (cli.samples - count) / rate
                                              : std::numeric_limits<double>::infinity();
                std::cout << "\r[cosserat-cpp] " << count << '/' << cli.samples
                          << " (" << std::fixed << std::setprecision(3)
                          << 100.0 * count / cli.samples << "%) | "
                          << std::setprecision(2) << rate << " samples/s | ETA "
                          << format_eta(eta) << std::flush;
            }
        });

        Eigen::setNbThreads(1);
        omp_set_dynamic(0);
        omp_set_num_threads(cli.threads);
#pragma omp parallel
        {
            const int thread_id = omp_get_thread_num();
            const int thread_count = omp_get_num_threads();
            const std::size_t begin = cli.samples * thread_id / thread_count;
            const std::size_t end = cli.samples * (thread_id + 1) / thread_count;
            StateVector previous_rotated = model.straight_state();
            StateVector previous_static = model.straight_state();
            CommandAngles previous_angles{};
            CommandAngles zero_angles{};
            double previous_rotated_pull = 0.0;
            double previous_static_pull = 0.0;
            bool has_rotated_warm_start = false;
            bool has_static_warm_start = false;

            for (std::size_t sorted_index = begin; sorted_index < end;
                 ++sorted_index) {
                const std::size_t sample = order[sorted_index];
                CsvRow& row = rows[sample];
                row[0] = static_cast<double>(sample + 1);
                row[1] = lact[sample];
                CommandAngles target_angles{};
                for (int i = 0; i < kSegments; ++i) {
                    row[2 + i] = angles_deg[sample][i];
                    target_angles[i + 1] = deg2rad(angles_deg[sample][i]);
                }

                const StateVector rotated_initial =
                    has_rotated_warm_start ? previous_rotated
                                           : model.straight_state();
                const CommandAngles rotated_start_angles =
                    has_rotated_warm_start ? previous_angles : zero_angles;
                const double rotated_start_pull =
                    has_rotated_warm_start ? previous_rotated_pull : 0.0;
                SolveResult rotated = solve_with_fallback(
                    model, target_angles, lact[sample], rotated_initial,
                    rotated_start_angles, rotated_start_pull);

                const StateVector static_initial =
                    has_static_warm_start ? previous_static : model.straight_state();
                const double static_start_pull =
                    has_static_warm_start ? previous_static_pull : 0.0;
                SolveResult stationary = solve_with_fallback(
                    model, zero_angles, lact[sample], static_initial, zero_angles,
                    static_start_pull);

                SampleDiagnostics& d = diagnostics[sample];
                d.rotated_residual = rotated.residual_norm;
                d.static_residual = stationary.residual_norm;
                d.rotated_tension = rotated.tension_n;
                d.static_tension = stationary.tension_n;
                d.success = rotated.success && stationary.success;

                if (rotated.success) {
                    previous_rotated = rotated.state;
                    previous_angles = target_angles;
                    previous_rotated_pull = lact[sample];
                    has_rotated_warm_start = true;
                } else {
                    has_rotated_warm_start = false;
                }
                if (stationary.success) {
                    previous_static = stationary.state;
                    previous_static_pull = lact[sample];
                    has_static_warm_start = true;
                } else {
                    has_static_warm_start = false;
                }

                if (d.success) {
                    fill_output(row, model.forward_pass(rotated.state, target_angles),
                                model.forward_pass(stationary.state, zero_angles));
                    success_count.fetch_add(1, std::memory_order_relaxed);
                }
                completed.fetch_add(1, std::memory_order_relaxed);
            }
        }

        work_done.store(true, std::memory_order_relaxed);
        reporter.join();
        const double solve_elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start_time)
                                         .count();
        std::cout << "\r[cosserat-cpp] " << completed.load() << '/' << cli.samples
                  << " (100.000%) | solving complete in " << std::fixed
                  << std::setprecision(1) << solve_elapsed << " s\n";
        std::cout << "[cosserat-cpp] writing CSV...\n";

        write_csv(cli.output, rows);
        const fs::path diagnostics_path =
            with_suffix(cli.output, ".diagnostics.csv");
        const fs::path metadata_path = with_suffix(cli.output, ".metadata.json");
        write_diagnostics(diagnostics_path, diagnostics);
        write_metadata(metadata_path, cli, parameters, solver_options,
                       success_count.load(), solve_elapsed, diagnostics_path);

        std::cout << "[cosserat-cpp] CSV: " << fs::absolute(cli.output) << '\n'
                  << "[cosserat-cpp] diagnostics: "
                  << fs::absolute(diagnostics_path) << '\n'
                  << "[cosserat-cpp] metadata: " << fs::absolute(metadata_path)
                  << '\n'
                  << "[cosserat-cpp] success: " << success_count.load() << '/'
                  << cli.samples << '\n';
        return success_count.load() == cli.samples ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "[cosserat-cpp] ERROR: " << error.what() << '\n';
        return 1;
    }
}
#endif
