#define COSSERAT_DATASET_CORE_ONLY
#include "cosserat_dataset.cpp"

namespace {

constexpr int kDynamicColumns = 74;
using DynamicRow = std::array<double, kDynamicColumns>;

struct DynamicCli {
    fs::path config = "cosserat_forward_kinematics/default_parameters.json";
    fs::path output;
    int trajectories = 2500;
    int steps_per_trajectory = 160;
    double lact_min_m = 0.0;
    double lact_max_m = 0.05;
    double angle_min_deg = -180.0;
    double angle_max_deg = 180.0;
    double delta_lact_max_m = 0.0004;
    double delta_angle_max_deg = 1.5;
    double zero_start_ratio = 0.45;
    double near_zero_start_ratio = 0.35;
    double near_zero_lact_max_m = 0.004;
    double near_zero_angle_max_deg = 12.0;
    double increment_persistence = 0.75;
    double tendon_azimuth_deg = 0.0;
    std::uint64_t seed = 42;
    int threads = 24;
};

struct TransitionDiagnostics {
    bool success = false;
    double residual_norm = std::numeric_limits<double>::infinity();
    double tension_n = std::numeric_limits<double>::quiet_NaN();
};

void print_dynamic_usage(const char* executable) {
    std::cout
        << "Usage: " << executable << " --output FILE [options]\n"
        << "  --trajectories N               default 2500\n"
        << "  --steps-per-trajectory N       default 160\n"
        << "  --lact-min-m X                 default 0\n"
        << "  --lact-max-m X                 default 0.05\n"
        << "  --angle-min-deg X              default -180\n"
        << "  --angle-max-deg X              default 180\n"
        << "  --delta-lact-max-m X           default 0.0004\n"
        << "  --delta-angle-max-deg X        default 1.5\n"
        << "  --zero-start-ratio X           default 0.45\n"
        << "  --near-zero-start-ratio X      default 0.35\n"
        << "  --near-zero-lact-max-m X       default 0.004\n"
        << "  --near-zero-angle-max-deg X    default 12\n"
        << "  --increment-persistence X      default 0.75\n"
        << "  --tendon-azimuth-deg X         default 0\n"
        << "  --seed N                       default 42\n"
        << "  --threads N                    default 24\n"
        << "  --config FILE                  physical/solver JSON\n";
}

DynamicCli parse_dynamic_cli(int argc, char** argv) {
    DynamicCli options;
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
        } else if (arg == "--config") {
            options.config = require_value(i);
        } else if (arg == "--trajectories") {
            options.trajectories = std::stoi(require_value(i));
        } else if (arg == "--steps-per-trajectory") {
            options.steps_per_trajectory = std::stoi(require_value(i));
        } else if (arg == "--lact-min-m") {
            options.lact_min_m = std::stod(require_value(i));
        } else if (arg == "--lact-max-m") {
            options.lact_max_m = std::stod(require_value(i));
        } else if (arg == "--angle-min-deg") {
            options.angle_min_deg = std::stod(require_value(i));
        } else if (arg == "--angle-max-deg") {
            options.angle_max_deg = std::stod(require_value(i));
        } else if (arg == "--delta-lact-max-m") {
            options.delta_lact_max_m = std::stod(require_value(i));
        } else if (arg == "--delta-angle-max-deg") {
            options.delta_angle_max_deg = std::stod(require_value(i));
        } else if (arg == "--zero-start-ratio") {
            options.zero_start_ratio = std::stod(require_value(i));
        } else if (arg == "--near-zero-start-ratio") {
            options.near_zero_start_ratio = std::stod(require_value(i));
        } else if (arg == "--near-zero-lact-max-m") {
            options.near_zero_lact_max_m = std::stod(require_value(i));
        } else if (arg == "--near-zero-angle-max-deg") {
            options.near_zero_angle_max_deg = std::stod(require_value(i));
        } else if (arg == "--increment-persistence") {
            options.increment_persistence = std::stod(require_value(i));
        } else if (arg == "--tendon-azimuth-deg") {
            options.tendon_azimuth_deg = std::stod(require_value(i));
        } else if (arg == "--seed") {
            options.seed = std::stoull(require_value(i));
        } else if (arg == "--threads") {
            options.threads = std::stoi(require_value(i));
        } else if (arg == "--help" || arg == "-h") {
            print_dynamic_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (options.output.empty()) throw std::runtime_error("--output is required");
    if (options.trajectories < 1 || options.steps_per_trajectory < 1 ||
        options.threads < 1) {
        throw std::runtime_error("trajectories, steps, and threads must be positive");
    }
    if (!(0.0 <= options.lact_min_m &&
          options.lact_min_m < options.lact_max_m)) {
        throw std::runtime_error("expected 0 <= lact-min < lact-max");
    }
    if (!(options.angle_min_deg < options.angle_max_deg) ||
        options.delta_lact_max_m <= 0.0 || options.delta_angle_max_deg <= 0.0) {
        throw std::runtime_error("invalid command bounds or increment limits");
    }
    if (options.zero_start_ratio < 0.0 || options.near_zero_start_ratio < 0.0 ||
        options.zero_start_ratio + options.near_zero_start_ratio > 1.0) {
        throw std::runtime_error("invalid initial-state mixture ratios");
    }
    if (options.increment_persistence < 0.0 ||
        options.increment_persistence > 1.0) {
        throw std::runtime_error("increment persistence must be in [0, 1]");
    }
    return options;
}

double uniform(std::mt19937_64& generator, double lower, double upper) {
    return std::uniform_real_distribution<double>(lower, upper)(generator);
}

double clamp_value(double value, double lower, double upper) {
    return std::min(std::max(value, lower), upper);
}

CommandAngles command_angles(const std::array<double, kSegments>& angles_deg) {
    CommandAngles result{};
    for (int i = 0; i < kSegments; ++i) result[i + 1] = deg2rad(angles_deg[i]);
    return result;
}

void sample_initial_command(
    const DynamicCli& cli, std::mt19937_64& generator, double& lact,
    std::array<double, kSegments>& angles_deg) {
    const double mode = uniform(generator, 0.0, 1.0);
    if (mode < cli.zero_start_ratio) {
        lact = 0.0;
        angles_deg.fill(0.0);
    } else if (mode < cli.zero_start_ratio + cli.near_zero_start_ratio) {
        lact = uniform(generator, cli.lact_min_m,
                       std::min(cli.lact_max_m, cli.near_zero_lact_max_m));
        for (double& angle : angles_deg) {
            angle = uniform(generator, -cli.near_zero_angle_max_deg,
                            cli.near_zero_angle_max_deg);
        }
    } else {
        lact = uniform(generator, cli.lact_min_m, cli.lact_max_m);
        for (double& angle : angles_deg) {
            angle = uniform(generator, cli.angle_min_deg, cli.angle_max_deg);
        }
    }
}

void write_positions(DynamicRow& row, int offset, const ForwardData& data) {
    int cursor = offset;
    for (int disk = 1; disk < kDisks; ++disk) {
        for (int axis = 0; axis < 3; ++axis) {
            row[cursor++] = 100.0 * data.positions[disk](axis);
        }
    }
}

std::vector<std::string> dynamic_header() {
    std::vector<std::string> header = {"traj_id", "step_idx", "cmd_Lact_m"};
    for (int disk = 2; disk <= 11; ++disk) {
        header.push_back("cmd_Disk" + std::to_string(disk) + "_deg");
    }
    for (const std::string prefix : {"cur_", "next_"}) {
        for (int disk = 1; disk <= 10; ++disk) {
            for (const std::string axis : {"X", "Y", "Z"}) {
                header.push_back(prefix + "Disk" + std::to_string(disk) + "_" +
                                 axis + "_cm");
            }
        }
    }
    header.push_back("exitflag_next");
    return header;
}

void write_dynamic_csv(const fs::path& path, const std::vector<DynamicRow>& rows) {
    fs::create_directories(path.parent_path());
    std::ofstream output(path);
    if (!output) throw std::runtime_error("cannot open output CSV: " + path.string());
    const auto header = dynamic_header();
    for (std::size_t i = 0; i < header.size(); ++i) {
        if (i) output << ',';
        output << header[i];
    }
    output << '\n' << std::setprecision(15);
    for (const auto& row : rows) {
        for (int column = 0; column < kDynamicColumns; ++column) {
            if (column) output << ',';
            output << row[column];
        }
        output << '\n';
    }
}

void write_transition_diagnostics(
    const fs::path& path, const std::vector<TransitionDiagnostics>& diagnostics,
    int steps_per_trajectory) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("cannot write diagnostics CSV: " + path.string());
    }
    output << "traj_id,step_idx,success,next_residual_norm,next_tension_n\n"
           << std::setprecision(15);
    for (std::size_t i = 0; i < diagnostics.size(); ++i) {
        const auto& value = diagnostics[i];
        output << i / steps_per_trajectory + 1 << ','
               << i % steps_per_trajectory << ',' << (value.success ? 1 : 0)
               << ',' << value.residual_norm << ',' << value.tension_n << '\n';
    }
}

void write_dynamic_metadata(
    const fs::path& path, const DynamicCli& cli, const Parameters& parameters,
    const SolverOptions& solver_options, std::size_t success_count,
    std::size_t initial_failure_count, double elapsed_seconds,
    const fs::path& diagnostics_path) {
    const std::size_t rows = static_cast<std::size_t>(cli.trajectories) *
                             cli.steps_per_trajectory;
    std::ofstream output(path);
    if (!output) throw std::runtime_error("cannot write metadata: " + path.string());
    output << std::setprecision(15)
           << "{\n"
           << "  \"format\": \"dynamic transition CSV compatible with legacy PCS dataset\",\n"
           << "  \"implementation\": \"C++17 Cosserat Eigen + OpenMP\",\n"
           << "  \"trajectories\": " << cli.trajectories << ",\n"
           << "  \"steps_per_trajectory\": " << cli.steps_per_trajectory << ",\n"
           << "  \"rows\": " << rows << ",\n"
           << "  \"successful_rows\": " << success_count << ",\n"
           << "  \"failed_rows\": " << rows - success_count << ",\n"
           << "  \"initial_failed_trajectories\": " << initial_failure_count << ",\n"
           << "  \"elapsed_seconds\": " << elapsed_seconds << ",\n"
           << "  \"threads\": " << cli.threads << ",\n"
           << "  \"seed\": " << cli.seed << ",\n"
           << "  \"lact_range_m\": [" << cli.lact_min_m << ", "
           << cli.lact_max_m << "],\n"
           << "  \"disk_angle_range_deg\": [" << cli.angle_min_deg << ", "
           << cli.angle_max_deg << "],\n"
           << "  \"delta_lact_max_m\": " << cli.delta_lact_max_m << ",\n"
           << "  \"delta_angle_max_deg\": " << cli.delta_angle_max_deg << ",\n"
           << "  \"zero_start_ratio\": " << cli.zero_start_ratio << ",\n"
           << "  \"near_zero_start_ratio\": " << cli.near_zero_start_ratio << ",\n"
           << "  \"increment_persistence\": " << cli.increment_persistence << ",\n"
           << "  \"lact_is_effective_tendon_shortening\": true,\n"
           << "  \"tendon_azimuth_deg\": " << cli.tendon_azimuth_deg << ",\n"
           << "  \"diagnostics_file\": \"" << diagnostics_path.filename().string()
           << "\",\n"
           << "  \"physical_parameters\": {\n"
           << "    \"segment_length_m\": " << parameters.segment_length_m << ",\n"
           << "    \"young_modulus_pa\": " << parameters.young_modulus_pa << ",\n"
           << "    \"poisson_ratio\": " << parameters.poisson_ratio << ",\n"
           << "    \"backbone_radius_m\": " << parameters.backbone_radius_m << ",\n"
           << "    \"tendon_routing_radius_m\": "
           << parameters.tendon_routing_radius_m << ",\n"
           << "    \"tendon_stiffness_n_per_m\": "
           << parameters.tendon_stiffness_n_per_m << ",\n"
           << "    \"moving_disk_mass_kg\": " << parameters.moving_disk_mass_kg
           << ",\n"
           << "    \"gravity_m_per_s2\": " << parameters.gravity_m_per_s2 << "\n"
           << "  },\n"
           << "  \"solver_options\": {\n"
           << "    \"integration_steps_per_segment\": "
           << solver_options.integration_steps_per_segment << ",\n"
           << "    \"fallback_pull_step_m\": "
           << solver_options.fallback_pull_step_m << ",\n"
           << "    \"fallback_angle_step_rad\": "
           << solver_options.fallback_angle_step_rad << ",\n"
           << "    \"residual_tolerance\": "
           << solver_options.residual_tolerance << "\n"
           << "  }\n"
           << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const DynamicCli cli = parse_dynamic_cli(argc, argv);
        Parameters parameters;
        SolverOptions solver_options;
        load_config(cli.config, parameters, solver_options);
        parameters.tendon_rest_azimuth_rad = deg2rad(cli.tendon_azimuth_deg);
        validate(parameters, solver_options);
        const CosseratModel model(parameters, solver_options);

        const std::size_t total_rows =
            static_cast<std::size_t>(cli.trajectories) * cli.steps_per_trajectory;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<DynamicRow> rows(total_rows);
        for (auto& row : rows) row.fill(nan);
        std::vector<TransitionDiagnostics> diagnostics(total_rows);

        std::atomic<int> completed_trajectories{0};
        std::atomic<std::size_t> success_count{0};
        std::atomic<std::size_t> initial_failure_count{0};
        std::atomic<bool> work_done{false};
        const auto start_time = std::chrono::steady_clock::now();

        std::cout << "[cosserat-dynamics] starting " << cli.trajectories
                  << " trajectories x " << cli.steps_per_trajectory << " steps ("
                  << total_rows << " rows) with " << cli.threads
                  << " OpenMP threads; Lact=[" << cli.lact_min_m << ", "
                  << cli.lact_max_m << "] m; angles=[" << cli.angle_min_deg << ", "
                  << cli.angle_max_deg << "] deg\n";

        std::thread reporter([&]() {
            while (!work_done.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                const int count =
                    completed_trajectories.load(std::memory_order_relaxed);
                const double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start_time).count();
                const double rate = count / std::max(elapsed, 1.0e-9);
                const double eta = rate > 0.0 ? (cli.trajectories - count) / rate
                                              : std::numeric_limits<double>::infinity();
                std::cout << "\r[cosserat-dynamics] " << count << '/'
                          << cli.trajectories << " trajectories (" << std::fixed
                          << std::setprecision(2)
                          << 100.0 * count / cli.trajectories << "%) | "
                          << std::setprecision(2) << rate << " traj/s | ETA "
                          << format_eta(eta) << std::flush;
            }
        });

        Eigen::setNbThreads(1);
        omp_set_dynamic(0);
        omp_set_num_threads(cli.threads);
#pragma omp parallel for schedule(dynamic, 1)
        for (int trajectory_index = 0; trajectory_index < cli.trajectories;
             ++trajectory_index) {
            const int trajectory_id = trajectory_index + 1;
            std::mt19937_64 generator(cli.seed + trajectory_id);
            double current_lact = 0.0;
            std::array<double, kSegments> current_angles_deg{};
            sample_initial_command(cli, generator, current_lact, current_angles_deg);
            CommandAngles current_angles = command_angles(current_angles_deg);
            CommandAngles zero_angles{};

            SolveResult current = solve_with_fallback(
                model, current_angles, current_lact, model.straight_state(),
                zero_angles, 0.0);
            if (!current.success) {
                initial_failure_count.fetch_add(1, std::memory_order_relaxed);
                for (int step = 0; step < cli.steps_per_trajectory; ++step) {
                    const std::size_t row_index =
                        static_cast<std::size_t>(trajectory_index) *
                            cli.steps_per_trajectory + step;
                    rows[row_index][0] = trajectory_id;
                    rows[row_index][1] = step;
                    rows[row_index][2] = current_lact;
                    for (int i = 0; i < kSegments; ++i) {
                        rows[row_index][3 + i] = current_angles_deg[i];
                    }
                    rows[row_index][kDynamicColumns - 1] = 0.0;
                    diagnostics[row_index].residual_norm = current.residual_norm;
                    diagnostics[row_index].tension_n = current.tension_n;
                }
                completed_trajectories.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            ForwardData current_data = model.forward_pass(current.state, current_angles);
            double previous_delta_lact = 0.0;
            std::array<double, kSegments> previous_delta_angles{};

            for (int step = 0; step < cli.steps_per_trajectory; ++step) {
                double delta_lact = cli.increment_persistence * previous_delta_lact +
                    (1.0 - cli.increment_persistence) *
                        uniform(generator, -cli.delta_lact_max_m,
                                cli.delta_lact_max_m);
                delta_lact = clamp_value(delta_lact, -cli.delta_lact_max_m,
                                         cli.delta_lact_max_m);
                std::array<double, kSegments> delta_angles{};
                std::array<double, kSegments> next_angles_deg{};
                for (int i = 0; i < kSegments; ++i) {
                    delta_angles[i] =
                        cli.increment_persistence * previous_delta_angles[i] +
                        (1.0 - cli.increment_persistence) *
                            uniform(generator, -cli.delta_angle_max_deg,
                                    cli.delta_angle_max_deg);
                    delta_angles[i] = clamp_value(
                        delta_angles[i], -cli.delta_angle_max_deg,
                        cli.delta_angle_max_deg);
                    next_angles_deg[i] = clamp_value(
                        current_angles_deg[i] + delta_angles[i], cli.angle_min_deg,
                        cli.angle_max_deg);
                }
                const double next_lact = clamp_value(
                    current_lact + delta_lact, cli.lact_min_m, cli.lact_max_m);
                const CommandAngles next_angles = command_angles(next_angles_deg);

                SolveResult next = solve_with_fallback(
                    model, next_angles, next_lact, current.state, current_angles,
                    current_lact);
                if (!next.success) {
                    const SolveResult cold_retry = solve_with_fallback(
                        model, next_angles, next_lact, model.straight_state(),
                        zero_angles, 0.0);
                    if (cold_retry.success ||
                        cold_retry.residual_norm < next.residual_norm) {
                        next = cold_retry;
                    }
                }

                const std::size_t row_index =
                    static_cast<std::size_t>(trajectory_index) *
                        cli.steps_per_trajectory + step;
                DynamicRow& row = rows[row_index];
                row[0] = trajectory_id;
                row[1] = step;
                row[2] = next_lact;
                for (int i = 0; i < kSegments; ++i) row[3 + i] = next_angles_deg[i];
                write_positions(row, 13, current_data);
                row[kDynamicColumns - 1] = next.success ? 1.0 : 0.0;

                TransitionDiagnostics& diagnostic = diagnostics[row_index];
                diagnostic.success = next.success;
                diagnostic.residual_norm = next.residual_norm;
                diagnostic.tension_n = next.tension_n;

                if (next.success) {
                    const ForwardData next_data =
                        model.forward_pass(next.state, next_angles);
                    write_positions(row, 43, next_data);
                    success_count.fetch_add(1, std::memory_order_relaxed);
                    current = next;
                    current_data = next_data;
                    current_lact = next_lact;
                    current_angles_deg = next_angles_deg;
                    current_angles = next_angles;
                    previous_delta_lact = delta_lact;
                    previous_delta_angles = delta_angles;
                } else {
                    previous_delta_lact = 0.0;
                    previous_delta_angles.fill(0.0);
                }
            }
            completed_trajectories.fetch_add(1, std::memory_order_relaxed);
        }

        work_done.store(true, std::memory_order_relaxed);
        reporter.join();
        const double elapsed_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start_time).count();
        std::cout << "\r[cosserat-dynamics] " << cli.trajectories << '/'
                  << cli.trajectories << " trajectories (100.00%) | solving complete in "
                  << std::fixed << std::setprecision(1) << elapsed_seconds << " s\n"
                  << "[cosserat-dynamics] writing CSV...\n";

        write_dynamic_csv(cli.output, rows);
        const fs::path diagnostics_path =
            with_suffix(cli.output, ".diagnostics.csv");
        const fs::path metadata_path = with_suffix(cli.output, ".metadata.json");
        write_transition_diagnostics(diagnostics_path, diagnostics,
                                     cli.steps_per_trajectory);
        write_dynamic_metadata(
            metadata_path, cli, parameters, solver_options, success_count.load(),
            initial_failure_count.load(), elapsed_seconds, diagnostics_path);

        std::cout << "[cosserat-dynamics] CSV: " << fs::absolute(cli.output) << '\n'
                  << "[cosserat-dynamics] diagnostics: "
                  << fs::absolute(diagnostics_path) << '\n'
                  << "[cosserat-dynamics] metadata: "
                  << fs::absolute(metadata_path) << '\n'
                  << "[cosserat-dynamics] success: " << success_count.load() << '/'
                  << total_rows << '\n';
        return success_count.load() == total_rows ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "cosserat_dynamics_dataset_cpp: " << error.what() << '\n';
        return 1;
    }
}
