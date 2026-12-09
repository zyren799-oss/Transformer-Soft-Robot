function repair_sorosim_benchmark(dataset_file)
%REPAIR_SOROSIM_BENCHMARK Re-solve any existing rows that fail validation.
data = load(dataset_file);
[S, params] = build_sorosim_robot();
n_samples = numel(data.pulls_m);
if ~isfield(data, 'angle_scale_applied')
    data.angle_scale_applied = ones(n_samples, 1);
end

for row = 1:n_samples
    valid = data.equilibrium_exitflags(row) > 0 && ...
        data.equilibrium_residual_norms(row) < 1e-6 && ...
        abs(data.length_residuals_m(row)) < 1e-5;
    if valid
        continue;
    end
    original_angles = data.angles_deg(row, :);
    for attempt = 1:4
        scale = 0.5^attempt;
        candidate_angles = scale * original_angles;
        timer = tic;
        [result, ~] = solve_sorosim_case(S, params, data.pulls_m(row), ...
            candidate_angles, data.tip_forces_robot_n(row, :), []);
        elapsed = toc(timer);
        valid = result.equilibrium_exitflag > 0 && ...
            result.equilibrium_residual_norm < 1e-6 && ...
            abs(result.length_residual_m) < 1e-5;
        if valid
            data.angles_deg(row, :) = candidate_angles;
            data.angle_scale_applied(row) = scale;
            data.family(row) = data.family(row) + "_angle_reduced";
            data.positions_m(row, :, :) = result.positions_m;
            data.directions(row, :) = result.tip_direction;
            data.tendon_points_m(row, :, :) = result.tendon_points_m;
            data.tensions_n(row) = result.tension_n;
            data.length_residuals_m(row) = result.length_residual_m;
            data.equilibrium_residual_norms(row) = result.equilibrium_residual_norm;
            data.equilibrium_exitflags(row) = result.equilibrium_exitflag;
            data.evaluation_counts(row) = result.evaluation_count;
            data.runtime_s(row) = elapsed;
            fprintf('Repaired row %d with angle scale %.3f.\n', row, scale);
            break;
        end
    end
    assert(valid, 'Could not repair row %d.', row);
end

data.family_labels = cellstr(data.family);
save(dataset_file, '-struct', 'data', '-v7');
fprintf('SOROSIM_REPAIR_OK %s\n', dataset_file);
end
