function chain_rule_batch_forward(input_mat, output_mat, legacy_model_root)
%CHAIN_RULE_BATCH_FORWARD Evaluate the historical chain-rule model in batch.
%
% input_mat must contain:
%   pulls_m   [N x 1]
%   angles_deg [N x 10], corresponding to disks 1..10 (base disk fixed)
%
% The physical parameters intentionally match
% chain_rule_model_disk_rotation_demo_elastic_energy.m and
% chain_rule_control_data_collection.m exactly.

arguments
    input_mat (1,:) char
    output_mat (1,:) char
    legacy_model_root (1,:) char
end

addpath(legacy_model_root);
inputs = load(input_mat);
pulls_m = double(inputs.pulls_m(:));
angles_deg = double(inputs.angles_deg);

if size(angles_deg, 1) ~= numel(pulls_m) || size(angles_deg, 2) ~= 10
    error('Expected pulls_m [N x 1] and angles_deg [N x 10].');
end

n = 10;
num_cases = numel(pulls_m);
Llist = 0.027 * ones(n, 1);

E = 80e9;
r = 0.0006;
rho = 6450;
I = pi * r^4 / 4;
J = pi * r^4 / 2;
K11 = E * I;
K22 = E * I;
nu = 0.30;
G = E / (2 * (1 + nu));
K33 = G * J;
K12 = 0;
K13 = 0;
K23 = 0;

Rrad = 0.008;
mL = 0.002 * ones(n, 1);
g = -9.81;
tendon_E = 1.5e9;
tendon_d = 0.00045;
tendon_A = pi * tendon_d^2 / 4;

x0 = 0.1 * ones(3 * n, 1);
opts = optimoptions('fsolve', 'Display', 'off', ...
    'FunctionTolerance', 1e-10, ...
    'StepTolerance', 1e-12, ...
    'OptimalityTolerance', 1e-10, ...
    'MaxIterations', 400, ...
    'Algorithm', 'levenberg-marquardt');

curvatures = zeros(num_cases, n, 3);
positions_cm = zeros(num_cases, n, 3);
directions = zeros(num_cases, 3);
exitflags = zeros(num_cases, 1);
solve_times_s = zeros(num_cases, 1);
tensions_n = zeros(num_cases, 1);
tendon_lengths_m = zeros(num_cases, 1);

fprintf('Evaluating historical chain-rule model: %d cases\n', num_cases);
for case_index = 1:num_cases
    Lact = pulls_m(case_index);
    if Lact < 0 || Lact >= sum(Llist)
        error('Invalid pull %.9g m at case %d.', Lact, case_index);
    end
    alpha = zeros(n + 1, 1);
    alpha(2:end) = deg2rad(angles_deg(case_index, :));
    tendon_L0 = sum(Llist) - Lact;
    tendon_k = tendon_E * tendon_A / tendon_L0;

    solve_tic = tic;
    [kSol, tensionSol, P, Rall, exitflag, ~, Ltendon] = ...
        solve_tendon_pose_energy(Llist, Lact, alpha, ...
        K11, K12, K13, K22, K23, K33, Rrad, mL, g, ...
        tendon_k, x0, opts);
    solve_times_s(case_index) = toc(solve_tic);

    tip_direction = Rall(:, 3, end);
    tip_direction = tip_direction / max(norm(tip_direction), eps);
    curvatures(case_index, :, :) = kSol.';
    positions_cm(case_index, :, :) = P(:, 2:end).' * 100;
    directions(case_index, :) = tip_direction.';
    exitflags(case_index) = exitflag;
    tensions_n(case_index) = tensionSol;
    tendon_lengths_m(case_index) = Ltendon;

    fprintf('  %d/%d, exit=%d, %.3f s\n', ...
        case_index, num_cases, exitflag, solve_times_s(case_index));
end

parameter_names = { ...
    'segment_length_m', 'backbone_E_pa', 'backbone_radius_m', ...
    'backbone_density_kg_m3', 'poisson_ratio', 'tendon_radius_m', ...
    'disk_mass_kg', 'gravity_m_s2', 'tendon_E_pa', 'tendon_diameter_m'};
parameter_values = [ ...
    Llist(1), E, r, rho, nu, Rrad, mL(1), g, tendon_E, tendon_d];

save(output_mat, 'pulls_m', 'angles_deg', 'curvatures', 'positions_cm', ...
    'directions', 'exitflags', 'solve_times_s', 'tensions_n', ...
    'tendon_lengths_m', 'parameter_names', 'parameter_values', '-v7');
fprintf('Saved: %s\n', output_mat);
end
