function run_sorosim_pilot(output_file)
%RUN_SOROSIM_PILOT Build and solve one nontrivial reproducibility case.
if nargin < 1
    output_file = fullfile(fileparts(fileparts(mfilename('fullpath'))), ...
        'results', 'pilot_case.mat');
end
[S, params] = build_sorosim_robot();
pull_m = 0.010;
angles_deg = [0, 0, 25, 25, -20, -20, 35, 35, 0, 0];
tip_force_robot_n = [0.03, -0.02, 0.0981];
tic;
[result, q] = solve_sorosim_case(S, params, pull_m, angles_deg, ...
    tip_force_robot_n, []);
runtime_s = toc;
save(output_file, 'result', 'q', 'params', 'runtime_s');
fprintf(['SOROSIM_PILOT_OK runtime=%.3fs tension=%.6fN ', ...
    'length_residual=%.6gmm equilibrium_residual=%.6g tip_mm=[%.3f %.3f %.3f]\n'], ...
    runtime_s, result.tension_n, 1000 * result.length_residual_m, ...
    result.equilibrium_residual_norm, 1000 * result.positions_m(end, :));
end

