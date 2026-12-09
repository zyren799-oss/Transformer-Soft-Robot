function generate_sorosim_no_load(output_file, n_samples, random_seed)
%GENERATE_SOROSIM_NO_LOAD Generate an independent unloaded SoRoSim dataset.
%
% The terminal external wrench is zero for every configuration. Gravity and
% the guide-disk self weight remain enabled. Inputs match the complete 1003
% training-domain definition: pull U(0, 40 mm) and ten independent guide
% rotations U(-180, 180 deg). Failed candidates are rejected and resampled;
% their angles are never reduced.

if nargin < 1 || isempty(output_file)
    output_file = fullfile(fileparts(fileparts(mfilename('fullpath'))), ...
        'results', 'no_load_250', 'sorosim_no_load_250.mat');
end
if nargin < 2 || isempty(n_samples)
    n_samples = 250;
end
if nargin < 3 || isempty(random_seed)
    random_seed = 20261005;
end

output_file = char(output_file);
output_dir = fileparts(output_file);
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end
partial_file = [output_file(1:end-4), '_partial.mat'];
checkpoint_interval = 5;
max_candidate_attempts = 20;

if exist(output_file, 'file')
    existing = load(output_file, 'metadata');
    if isfield(existing, 'metadata') && ...
            existing.metadata.sample_count == n_samples && ...
            existing.metadata.random_seed == random_seed
        fprintf('SOROSIM_NO_LOAD_EXISTS samples=%d saved=%s\n', ...
            n_samples, output_file);
        return;
    end
    error('Refusing to overwrite an existing dataset: %s', output_file);
end

[S, params] = build_sorosim_robot();
pulls_m = nan(n_samples, 1);
angles_deg = nan(n_samples, 10);
tip_forces_robot_n = zeros(n_samples, 3);
family = repmat("independent_uniform_no_load", n_samples, 1);
positions_m = nan(n_samples, 11, 3);
directions = nan(n_samples, 3);
tendon_points_m = nan(n_samples, 11, 3);
tensions_n = nan(n_samples, 1);
length_residuals_m = nan(n_samples, 1);
equilibrium_residual_norms = nan(n_samples, 1);
equilibrium_exitflags = nan(n_samples, 1);
evaluation_counts = nan(n_samples, 1);
runtime_s = nan(n_samples, 1);
candidate_attempts = zeros(n_samples, 1);
angle_scale_applied = ones(n_samples, 1);
rejected_candidate_count = 0;
completed_samples = 0;
total_runtime_s = 0;
q_seed = [];

if exist(partial_file, 'file')
    partial = load(partial_file);
    expected = {'pulls_m', 'angles_deg', 'positions_m', 'directions', ...
        'tendon_points_m', 'tensions_n', 'length_residuals_m', ...
        'equilibrium_residual_norms', 'equilibrium_exitflags', ...
        'evaluation_counts', 'runtime_s', 'candidate_attempts', ...
        'rejected_candidate_count', 'completed_samples', 'rng_state', ...
        'total_runtime_s'};
    assert(all(isfield(partial, expected)), ...
        'Partial checkpoint does not contain the expected fields.');
    assert(numel(partial.pulls_m) == n_samples, ...
        'Partial checkpoint sample count does not match.');
    pulls_m = partial.pulls_m;
    angles_deg = partial.angles_deg;
    positions_m = partial.positions_m;
    directions = partial.directions;
    tendon_points_m = partial.tendon_points_m;
    tensions_n = partial.tensions_n;
    length_residuals_m = partial.length_residuals_m;
    equilibrium_residual_norms = partial.equilibrium_residual_norms;
    equilibrium_exitflags = partial.equilibrium_exitflags;
    evaluation_counts = partial.evaluation_counts;
    runtime_s = partial.runtime_s;
    candidate_attempts = partial.candidate_attempts;
    rejected_candidate_count = partial.rejected_candidate_count;
    completed_samples = partial.completed_samples;
    total_runtime_s = partial.total_runtime_s;
    rng(partial.rng_state);
    fprintf('Resuming no-load generation at row %d/%d from %s\n', ...
        completed_samples + 1, n_samples, partial_file);
else
    rng(random_seed, 'twister');
end

run_timer = tic;
for row = completed_samples + 1:n_samples
    accepted = false;
    case_timer = tic;
    last_error = '';
    for attempt = 1:max_candidate_attempts
        candidate_attempts(row) = attempt;
        candidate_pull_m = 0.040 * rand();
        candidate_angles_deg = -180 + 360 * rand(1, 10);
        try
            [result, candidate_q] = solve_sorosim_case(S, params, ...
                candidate_pull_m, candidate_angles_deg, [0, 0, 0], q_seed);
            accepted = result.equilibrium_exitflag > 0 && ...
                result.equilibrium_residual_norm < 1e-6 && ...
                abs(result.length_residual_m) < 1e-5 && ...
                all(isfinite(result.positions_m), 'all') && ...
                all(isfinite(result.tip_direction));
        catch exception
            accepted = false;
            last_error = exception.message;
        end
        if accepted
            pulls_m(row) = candidate_pull_m;
            angles_deg(row, :) = candidate_angles_deg;
            positions_m(row, :, :) = result.positions_m;
            directions(row, :) = result.tip_direction;
            tendon_points_m(row, :, :) = result.tendon_points_m;
            tensions_n(row) = result.tension_n;
            length_residuals_m(row) = result.length_residual_m;
            equilibrium_residual_norms(row) = result.equilibrium_residual_norm;
            equilibrium_exitflags(row) = result.equilibrium_exitflag;
            evaluation_counts(row) = result.evaluation_count;
            q_seed = candidate_q;
            break;
        end
        rejected_candidate_count = rejected_candidate_count + 1;
        q_seed = [];
        fprintf('[%03d/%03d] rejected candidate %d: %s\n', ...
            row, n_samples, attempt, last_error);
    end
    assert(accepted, ...
        'Could not obtain a converged sample for row %d after %d candidates.', ...
        row, max_candidate_attempts);

    runtime_s(row) = toc(case_timer);
    completed_samples = row;
    fprintf(['[%03d/%03d] no_load pull=%6.2fmm tension=%8.3fN ', ...
        'tip=[%8.2f %8.2f %8.2f]mm attempts=%d runtime=%6.2fs\n'], ...
        row, n_samples, 1000 * pulls_m(row), tensions_n(row), ...
        1000 * squeeze(positions_m(row, end, :)), ...
        candidate_attempts(row), runtime_s(row));

    if mod(row, checkpoint_interval) == 0 || row == n_samples
        total_runtime_s = total_runtime_s + toc(run_timer);
        rng_state = rng;
        save(partial_file, 'pulls_m', 'angles_deg', 'tip_forces_robot_n', ...
            'family', 'positions_m', 'directions', 'tendon_points_m', ...
            'tensions_n', 'length_residuals_m', ...
            'equilibrium_residual_norms', 'equilibrium_exitflags', ...
            'evaluation_counts', 'runtime_s', 'candidate_attempts', ...
            'angle_scale_applied', 'rejected_candidate_count', ...
            'completed_samples', 'total_runtime_s', 'rng_state', '-v7');
        run_timer = tic;
    end
end
total_runtime_s = total_runtime_s + toc(run_timer);

metadata.generator = mfilename;
metadata.random_seed = random_seed;
metadata.sample_count = n_samples;
metadata.input_sampling = 'independent uniform random';
metadata.pull_range_m = [0, 0.040];
metadata.disk_angle_range_deg = [-180, 180];
metadata.failed_candidate_policy = 'reject and resample; never scale angles';
metadata.rejected_candidate_count = rejected_candidate_count;
metadata.external_terminal_force_n = [0, 0, 0];
metadata.gravity_and_disk_self_weight_enabled = true;
metadata.ground_truth = 'SoRoSim GVS static equilibrium';
metadata.training_data_used = false;
metadata.observation_for_state_estimation = ...
    'terminal position and axial direction only';
metadata.score_targets = 'ten downstream disk centers';
metadata.robot_axis_definition = '+Z points downward along the hanging arm';
metadata.tendon_force_sign = ...
    'negative SoRoSim generalized force corresponds to positive tension';
metadata.params = params;
family_labels = cellstr(family);

save(output_file, 'pulls_m', 'angles_deg', 'tip_forces_robot_n', ...
    'family', 'family_labels', 'positions_m', 'directions', ...
    'tendon_points_m', 'tensions_n', 'length_residuals_m', ...
    'equilibrium_residual_norms', 'equilibrium_exitflags', ...
    'evaluation_counts', 'runtime_s', 'candidate_attempts', ...
    'angle_scale_applied', 'rejected_candidate_count', 'total_runtime_s', ...
    'metadata', '-v7');
if exist(partial_file, 'file')
    delete(partial_file);
end
fprintf(['SOROSIM_NO_LOAD_OK samples=%d rejected=%d ', ...
    'total_runtime=%.3fs saved=%s\n'], ...
    n_samples, rejected_candidate_count, total_runtime_s, output_file);
end
