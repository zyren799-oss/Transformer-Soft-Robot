% ========================================================================
% Control layer: random Lact + disk rotations data collection
% - Parallel-ready random sampling with shared tendon-energy solver
% - Single CSV output (batch write, lower I/O overhead)
% - Static baseline + all end points visualization
% ========================================================================

clear
clc
close all

% ---------------------------
% User settings
% ---------------------------
num_samples = 100000;          % number of random samples
lact_min = 0.0;              % m
lact_max = 0.04;             % m
angle_min_deg = -180;        % deg
angle_max_deg = 180;         % deg
max_adjacent_diff_deg = 180; % deg, |Disk(i+1)-Disk(i)| upper bound
enable_parallel = true;      % use parfor when toolbox available
progress_update_stride = 20; % reduce progress I/O overhead (larger -> faster)
collect_static_per_sample = true; % false: skip static solve per sample for speed

% Segments and disk rotation selection
n = 10;  % number of segments (disks are 1..n+1)
rotating_disks = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11];  % user-specified disk numbers (1-based)

% Validate disk indices
if any(rotating_disks < 1) || any(rotating_disks > n+1)
    error('rotating_disks must be within 1..n+1. Current n=%d.', n);
end

% Output folder
output_folder = 'Data_random_Lact_rotations_100000_2_filter';
if ~exist(output_folder, 'dir')
    mkdir(output_folder);
end

% ---------------------------
% Model parameters (same as baseline demo)
% ---------------------------
Llist = 0.027 * ones(n,1);
E = 80e9;                 % Pa
r = 0.0006;               % m
rho = 6450;               % kg/m3
I = pi * r^4 / 4;
J = pi * r^4 / 2;
K11 = E * I;
K22 = E * I;
nu = 0.30;
G = E / (2 * (1 + nu));
K33 = G * J;
K12 = 0; K13 = 0; K23 = 0;

Rrad = 0.008;             % tendon radius from backbone (m)
mL = 0.002 * ones(n,1);
g = -9.81;

% Elastic tendon parameters
tendon_E = 1.5e9;         % Pa
tendon_d = 0.00045;       % m
tendon_A = pi * tendon_d^2 / 4;

% Solver options
opts = optimoptions('fsolve', 'Display', 'off', ...
    'FunctionTolerance', 1e-10, ...
    'StepTolerance', 1e-12, ...
    'OptimalityTolerance', 1e-10, ...
    'MaxIterations', 400, ...
    'Algorithm', 'levenberg-marquardt');

% Fixed initial guess
x0 = 0.1 * ones(3*n, 1);
alpha_static = zeros(n+1, 1);
num_rot = numel(rotating_disks);

% Random seed + pre-generated random samples for deterministic parallel behavior
rng('shuffle');
Lact_all = lact_min + (lact_max - lact_min) .* rand(num_samples, 1);
angles_all_deg = generate_sequential_angles( ...
    num_samples, num_rot, angle_min_deg, angle_max_deg, max_adjacent_diff_deg);

% Storage
exitflag_rot = zeros(num_samples, 1);
exitflag_static = zeros(num_samples, 1);

% Row format:
% [SampleID, Lact, DiskAngles..., RotEnd(3), StaticEnd(3), RotDisks(3*(n+1)),
%  StaticDisks(3*(n+1)), RotOri(3), StaticOri(3)]
num_cols = 2 + num_rot + 6 + 6*(n+1) + 6;
data_rows = zeros(num_samples, num_cols);

fprintf('Starting %d random samples...\n', num_samples);

% Parallel setup
can_use_parfor = false;
if enable_parallel && license('test', 'Distrib_Computing_Toolbox')
    try
        pool = gcp('nocreate');
        if isempty(pool)
            parpool('threads');
        end
        can_use_parfor = true;
    catch ME
        warning('Parallel pool setup failed. Falling back to serial loop. %s', ME.message);
    end
end

if can_use_parfor
    fprintf('Running with parfor.\n');
    progress_bar_reset(num_samples, 'Sampling');
    dq = parallel.pool.DataQueue;
    afterEach(dq, @(inc) progress_bar_tick(inc));
    parfor s = 1:num_samples
        [data_rows(s, :), exitflag_rot(s), exitflag_static(s)] = run_one_sample( ...
            s, Lact_all(s), angles_all_deg(s, :), n, rotating_disks, Llist, ...
            K11, K12, K13, K22, K23, K33, Rrad, mL, g, tendon_E, tendon_A, ...
            x0, opts, alpha_static, num_cols, collect_static_per_sample);
        if mod(s, progress_update_stride) == 0
            send(dq, progress_update_stride);
        elseif s == num_samples
            rem_last = mod(num_samples, progress_update_stride);
            if rem_last > 0
                send(dq, rem_last);
            end
        end
    end
    progress_bar_finish();
else
    fprintf('Running with serial for-loop.\n');
    progress_bar_reset(num_samples, 'Sampling');
    for s = 1:num_samples
        [data_rows(s, :), exitflag_rot(s), exitflag_static(s)] = run_one_sample( ...
            s, Lact_all(s), angles_all_deg(s, :), n, rotating_disks, Llist, ...
            K11, K12, K13, K22, K23, K33, Rrad, mL, g, tendon_E, tendon_A, ...
            x0, opts, alpha_static, num_cols, collect_static_per_sample);
        if mod(s, progress_update_stride) == 0
            progress_bar_tick(progress_update_stride);
        elseif s == num_samples
            rem_last = mod(num_samples, progress_update_stride);
            if rem_last > 0
                progress_bar_tick(rem_last);
            end
        end
    end
    progress_bar_finish();
end

% End points are already in data_rows; slicing avoids extra data transfer from workers.
rot_end_cols = (3 + num_rot):(5 + num_rot);
static_end_cols = (6 + num_rot):(8 + num_rot);
end_points_cm = data_rows(:, rot_end_cols).';
end_points_cm_static = data_rows(:, static_end_cols).';

% Report convergence
num_fail_rot = nnz(exitflag_rot <= 0);
num_fail_static = nnz(exitflag_static <= 0);
if num_fail_rot > 0
    warning('Rotating case: %d/%d samples did not converge.', num_fail_rot, num_samples);
end
if collect_static_per_sample && num_fail_static > 0
    warning('Static case: %d/%d samples did not converge.', num_fail_static, num_samples);
end

% ---------------------------
% Save CSV once (faster I/O)
% ---------------------------
timestamp = datestr(now, 'yyyymmdd_HHMMSS');
all_csv_path = fullfile(output_folder, sprintf('all_samples_%s.csv', timestamp));
header_cells = build_header(n, rotating_disks);

fid_all = fopen(all_csv_path, 'w');
fprintf(fid_all, '%s\n', strjoin(header_cells, ','));
fclose(fid_all);
writematrix(data_rows, all_csv_path, 'WriteMode', 'append');
fprintf('All samples saved to: %s\n', all_csv_path);

% ---------------------------
% Visualization: static arm + all end points
% ---------------------------
figure('Name', 'Static Arm + All End Points', 'Position', [120, 120, 900, 700]);
hold on;

Lact_static_vis = 0.0;
tendon_L0_static = sum(Llist) - Lact_static_vis;
tendon_k_static = tendon_E * tendon_A / tendon_L0_static;
[kSol_static_vis, tension_static_vis, ~, ~, exitflag_static_vis] = solve_tendon_pose_energy( ...
    Llist, Lact_static_vis, alpha_static, ...
    K11, K12, K13, K22, K23, K33, Rrad, mL, g, tendon_k_static, x0, opts);
if exitflag_static_vis <= 0
    warning('Static pose: fsolve did not converge (exitflag=%d).', exitflag_static_vis);
end

N = 11;
disk_thickness = 0.001;
plot_cosserat_multiseg(kSol_static_vis', Llist, [0;0;0], eye(3), N, Rrad, alpha_static, tension_static_vis, disk_thickness);

scatter3(end_points_cm(1,:), end_points_cm(2,:), end_points_cm(3,:), 60, 'filled');
grid on;
axis equal;
xlabel('X (cm)');
ylabel('Y (cm)');
zlabel('Z (cm)');
set(gca, 'ZDir', 'reverse');
title('Static Arm and End Points (Random Samples)');
legend({'Static arm', 'End points'}, 'Location', 'best');
hold off;

fig_path = fullfile(output_folder, 'all_end_points.png');
saveas(gcf, fig_path);
fprintf('All end points figure saved: %s\n', fig_path);
fprintf('Done.\n');

function [row, exitflag_rot, exitflag_static] = run_one_sample( ...
    sample_id, Lact, angles_deg, n, rotating_disks, Llist, ...
    K11, K12, K13, K22, K23, K33, Rrad, mL, g, tendon_E, tendon_A, ...
    x0, opts, alpha_static, num_cols, collect_static_per_sample)
% Run rotating/static solve for one sample and pack one CSV row.

alpha = zeros(n+1, 1);
alpha(rotating_disks) = deg2rad(angles_deg(:));

tendon_L0 = sum(Llist) - Lact;
tendon_k = tendon_E * tendon_A / tendon_L0;

[~, ~, P_rot, Rall_rot, exitflag_rot] = solve_tendon_pose_energy( ...
    Llist, Lact, alpha, K11, K12, K13, K22, K23, K33, ...
    Rrad, mL, g, tendon_k, x0, opts);

if collect_static_per_sample
    [~, ~, P_static, Rall_static, exitflag_static] = solve_tendon_pose_energy( ...
        Llist, Lact, alpha_static, K11, K12, K13, K22, K23, K33, ...
        Rrad, mL, g, tendon_k, x0, opts);
else
    P_static = nan(3, n+1);
    Rall_static = nan(3, 3, n+1);
    exitflag_static = 1;
end

end_cm_rot = P_rot(:, end) * 100;
end_cm_static = P_static(:, end) * 100;
ori_rot = Rall_rot(:, 3, end);
ori_static = Rall_static(:, 3, end);
ori_rot = ori_rot / max(norm(ori_rot), eps);            % end-disk orientation unit vector
ori_static = ori_static / max(norm(ori_static), eps);   % end-disk orientation unit vector

row = zeros(1, num_cols);
idx = 1;
row(idx) = sample_id; idx = idx + 1;
row(idx) = Lact; idx = idx + 1;
nr = numel(angles_deg);
row(idx:idx+nr-1) = angles_deg; idx = idx + nr;
row(idx:idx+2) = end_cm_rot.'; idx = idx + 3;
row(idx:idx+2) = end_cm_static.'; idx = idx + 3;

for d = 1:(n+1)
    row(idx:idx+2) = (P_rot(:, d) * 100).';
    idx = idx + 3;
end
for d = 1:(n+1)
    row(idx:idx+2) = (P_static(:, d) * 100).';
    idx = idx + 3;
end

row(idx:idx+2) = ori_rot.'; idx = idx + 3;
row(idx:idx+2) = ori_static.';
end

function header_cells = build_header(n, rotating_disks)
% Build CSV header names matching row layout.
header_cells = {'SampleID', 'Lact(m)'};
for i = 1:numel(rotating_disks)
    header_cells{end+1} = sprintf('Disk%d_deg', rotating_disks(i)); %#ok<AGROW>
end
header_cells = [header_cells, {'Rot_EndX(cm)', 'Rot_EndY(cm)', 'Rot_EndZ(cm)'}];
header_cells = [header_cells, {'Static_EndX(cm)', 'Static_EndY(cm)', 'Static_EndZ(cm)'}];
for d = 0:n
    header_cells{end+1} = sprintf('Rot_Disk%d_X(cm)', d); %#ok<AGROW>
    header_cells{end+1} = sprintf('Rot_Disk%d_Y(cm)', d); %#ok<AGROW>
    header_cells{end+1} = sprintf('Rot_Disk%d_Z(cm)', d); %#ok<AGROW>
end
for d = 0:n
    header_cells{end+1} = sprintf('Static_Disk%d_X(cm)', d); %#ok<AGROW>
    header_cells{end+1} = sprintf('Static_Disk%d_Y(cm)', d); %#ok<AGROW>
    header_cells{end+1} = sprintf('Static_Disk%d_Z(cm)', d); %#ok<AGROW>
end
header_cells = [header_cells, {'Rot_EndDiskOriX', 'Rot_EndDiskOriY', 'Rot_EndDiskOriZ'}];
header_cells = [header_cells, {'Static_EndDiskOriX', 'Static_EndDiskOriY', 'Static_EndDiskOriZ'}];
end

function progress_bar_reset(total_count, label)
% Initialize shared state for command-line progress bar.
key = 'chain_rule_progress_state';
if isappdata(0, key)
    rmappdata(0, key);
end
st = struct();
st.total_count = total_count;
st.done_count = 0;
st.start_tic = tic;
st.last_print_tic = tic;
st.label = label;
setappdata(0, key, st);
print_progress_line(st);
end

function progress_bar_tick(increment)
% Advance progress and redraw line (throttled).
if nargin < 1
    increment = 1;
end
key = 'chain_rule_progress_state';
if ~isappdata(0, key)
    return;
end
st = getappdata(0, key);

st.done_count = min(st.done_count + increment, st.total_count);
elapsed_since_last = toc(st.last_print_tic);
is_final = st.done_count >= st.total_count;
if elapsed_since_last >= 0.2 || is_final
    print_progress_line(st);
    st.last_print_tic = tic;
end
setappdata(0, key, st);
end

function progress_bar_finish()
% Ensure final progress line reaches 100% and move to next line.
key = 'chain_rule_progress_state';
if ~isappdata(0, key)
    return;
end
st = getappdata(0, key);

st.done_count = st.total_count;
print_progress_line(st);
fprintf('\n');
rmappdata(0, key);
end

function print_progress_line(st)
% Single-line text progress bar with percent/rate/ETA.
bar_width = 28;
ratio = min(1, st.done_count / max(st.total_count, 1));
filled = floor(ratio * bar_width);
bar = [repmat('=', 1, filled), repmat('-', 1, bar_width - filled)];
pct = 100 * ratio;

elapsed = toc(st.start_tic);
rate = st.done_count / max(elapsed, eps);
remain = max(st.total_count - st.done_count, 0) / max(rate, eps);

fprintf('\r%s [%s] %6.2f%% (%d/%d) | %.2f it/s | ETA %s', ...
    st.label, bar, pct, st.done_count, st.total_count, rate, format_eta(remain));
end

function eta_str = format_eta(sec)
% Format seconds into HH:MM:SS for ETA display.
if ~isfinite(sec) || sec < 0
    eta_str = '--:--:--';
    return;
end

sec = round(sec);
h = floor(sec / 3600);
m = floor(mod(sec, 3600) / 60);
s = mod(sec, 60);
eta_str = sprintf('%02d:%02d:%02d', h, m, s);
end

function angles_all_deg = generate_sequential_angles( ...
    num_samples, num_rot, angle_min_deg, angle_max_deg, max_adjacent_diff_deg)
% Generate disk angles sequentially so adjacent difference is bounded.
%
% Rule:
% - First rotating disk is sampled in [angle_min_deg, angle_max_deg].
% - Each next disk i is sampled in:
%     [prev-max_adjacent_diff_deg, prev+max_adjacent_diff_deg]
%   and then clamped to global [angle_min_deg, angle_max_deg].

if max_adjacent_diff_deg < 0
    error('max_adjacent_diff_deg must be non-negative.');
end

angles_all_deg = zeros(num_samples, num_rot);
for s = 1:num_samples
    if num_rot <= 0
        continue;
    end

    % First disk angle: full global range
    angles_all_deg(s, 1) = angle_min_deg + ...
        (angle_max_deg - angle_min_deg) * rand();

    % Following disk angles: constrained by previous disk +/- max_adjacent_diff_deg
    for k = 2:num_rot
        prev = angles_all_deg(s, k-1);
        low = max(angle_min_deg, prev - max_adjacent_diff_deg);
        high = min(angle_max_deg, prev + max_adjacent_diff_deg);
        if high < low
            % This should not happen with valid limits, keep robust fallback.
            low = angle_min_deg;
            high = angle_max_deg;
        end
        angles_all_deg(s, k) = low + (high - low) * rand();
    end
end
end
