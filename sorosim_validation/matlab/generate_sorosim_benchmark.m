function generate_sorosim_benchmark(output_file)
%GENERATE_SOROSIM_BENCHMARK Generate an independent 48-case test dataset.
if nargin < 1
    output_file = fullfile(fileparts(fileparts(mfilename('fullpath'))), ...
        'results', 'sorosim_benchmark_48.mat');
end
rng(1005, 'twister');
[S, params] = build_sorosim_robot();

samples_per_family = 12;
n_samples = 4 * samples_per_family;
pulls_m = zeros(n_samples, 1);
angles_deg = zeros(n_samples, 10);
tip_forces_robot_n = zeros(n_samples, 3);
family = strings(n_samples, 1);

pull_schedule = linspace(0.0025, 0.030, samples_per_family).';
for local_index = 1:samples_per_family
    % Family 1: no guide rotation.
    row = local_index;
    pulls_m(row) = pull_schedule(local_index);
    family(row) = "parallel";

    % Family 2: rotations localized around physical guide disks 8 and 9.
    row = samples_per_family + local_index;
    pulls_m(row) = pull_schedule(local_index);
    magnitudes = [30, 60, 90];
    magnitude = magnitudes(mod(local_index - 1, 3) + 1);
    sign_value = 1 - 2 * mod(floor((local_index - 1) / 3), 2);
    angles_deg(row, 7:8) = sign_value * magnitude;
    family(row) = "localized_8_9";

    % Family 3: mechanically smooth guide rotations.
    row = 2 * samples_per_family + local_index;
    pulls_m(row) = pull_schedule(local_index);
    increments = 18 * randn(1, 10);
    angles_deg(row, :) = max(-90, min(90, cumsum(increments)));
    family(row) = "smooth_random";

    % Family 4: moderate independent rotations, within training support.
    row = 3 * samples_per_family + local_index;
    pulls_m(row) = pull_schedule(local_index);
    angles_deg(row, :) = -60 + 120 * rand(1, 10);
    family(row) = "independent_moderate";
end

% Four disturbance modes are balanced inside every shape family.
for row = 1:n_samples
    mode = mod(row - 1, 4);
    switch mode
        case 0
            tip_forces_robot_n(row, :) = [0, 0, 0];
        case 1
            tip_forces_robot_n(row, :) = [0, 0, 0.0981]; % 10 g payload
        case 2
            lateral = 0.03 + 0.05 * rand();
            tip_forces_robot_n(row, :) = [(-1)^row * lateral, 0, 0.0981];
        case 3
            lateral = 0.03 + 0.05 * rand();
            tip_forces_robot_n(row, :) = [0, (-1)^row * lateral, 0.0981];
    end
end

positions_m = zeros(n_samples, 11, 3);
directions = zeros(n_samples, 3);
tendon_points_m = zeros(n_samples, 11, 3);
tensions_n = zeros(n_samples, 1);
length_residuals_m = zeros(n_samples, 1);
equilibrium_residual_norms = zeros(n_samples, 1);
equilibrium_exitflags = zeros(n_samples, 1);
evaluation_counts = zeros(n_samples, 1);
runtime_s = zeros(n_samples, 1);
angle_scale_applied = ones(n_samples, 1);

q_seed = [];
total_timer = tic;
for row = 1:n_samples
    case_timer = tic;
    original_angles = angles_deg(row, :);
    for attempt = 1:4
        angle_scale_applied(row) = 0.5^(attempt - 1);
        angles_deg(row, :) = angle_scale_applied(row) * original_angles;
        [result, q_seed] = solve_sorosim_case(S, params, pulls_m(row), ...
            angles_deg(row, :), tip_forces_robot_n(row, :), q_seed);
        valid = result.equilibrium_exitflag > 0 && ...
            result.equilibrium_residual_norm < 1e-6 && ...
            abs(result.length_residual_m) < 1e-5;
        if valid
            break;
        end
        q_seed = [];
    end
    assert(valid, 'SoRoSim case %d did not pass convergence checks.', row);
    if angle_scale_applied(row) < 1
        family(row) = family(row) + "_angle_reduced";
    end
    runtime_s(row) = toc(case_timer);
    positions_m(row, :, :) = result.positions_m;
    directions(row, :) = result.tip_direction;
    tendon_points_m(row, :, :) = result.tendon_points_m;
    tensions_n(row) = result.tension_n;
    length_residuals_m(row) = result.length_residual_m;
    equilibrium_residual_norms(row) = result.equilibrium_residual_norm;
    equilibrium_exitflags(row) = result.equilibrium_exitflag;
    evaluation_counts(row) = result.evaluation_count;
    fprintf(['[%02d/%02d] %-20s pull=%5.1fmm tension=%7.3fN ', ...
        'tip=[%7.2f %7.2f %7.2f]mm runtime=%5.2fs\n'], ...
        row, n_samples, family(row), 1000 * pulls_m(row), tensions_n(row), ...
        1000 * squeeze(positions_m(row, end, :)), runtime_s(row));
end
total_runtime_s = toc(total_timer);

metadata.generator = mfilename;
metadata.random_seed = 1005;
metadata.sample_count = n_samples;
metadata.family_count = 4;
metadata.samples_per_family = samples_per_family;
metadata.ground_truth = 'SoRoSim GVS static equilibrium';
metadata.training_data_used = false;
metadata.observation_for_state_estimation = ...
    'SoRoSim terminal position and axial direction only';
metadata.score_targets = 'ten downstream disk centers';
metadata.robot_axis_definition = '+Z points downward along the hanging arm';
metadata.tendon_force_sign = ...
    'negative SoRoSim generalized force corresponds to positive tension';
metadata.params = params;
family_labels = cellstr(family);

save(output_file, 'pulls_m', 'angles_deg', 'tip_forces_robot_n', ...
    'family', 'family_labels', 'positions_m', 'directions', 'tendon_points_m', ...
    'tensions_n', 'length_residuals_m', 'equilibrium_residual_norms', ...
    'equilibrium_exitflags', 'evaluation_counts', 'runtime_s', ...
    'angle_scale_applied', 'total_runtime_s', 'metadata', '-v7');
fprintf('SOROSIM_BENCHMARK_OK samples=%d total_runtime=%.3fs saved=%s\n', ...
    n_samples, total_runtime_s, output_file);
end
