% ========================================================================
% Chain Rule Model with Disk Rotation Control - Tendon Energy Absorption
% ========================================================================
% Demonstrates how to control specific disk rotation angles
% 
% Features:
%   - Control individual disk rotation angles
%   - Automatic CSV recording of all disk positions
%   - Output folder: small_manipulator_with_rotation/
%   - Filename includes: timestamp, rotating disks, angles, direction, Lact
% ========================================================================

if exist('pred_json_path', 'var')
    tmp_pred_json_path = pred_json_path;
    clearvars -except tmp_pred_json_path
    pred_json_path = tmp_pred_json_path;
    clear tmp_pred_json_path
else
    clear
end
clc
close all
script_tic = tic;  % total runtime timer

% Runtime flags (can be overridden by caller via base workspace variable)
do_plot = true;
has_target = false;
target_cm = [];
target_orientation_unit = [];
pred_source_path = '';

% This script solves the Cosserat-chain model with an elastic tendon
% energy term (instead of an inextensible tendon constraint). The geometry,
% visualization, and CSV output are identical to the baseline demo.

% Model discretization
n = 10;  % number of segments
Llist = 0.027*ones(n,1);
% Backbone material and geometry
E = 80e9;  % 50 GPa
r = 0.0006;  % 0.8 mm radius
rho = 6450;  % kg/m3
I = pi*r^4/4;
J = pi*r^4/2;

% Stiffness coefficients (diagonal Kirchhoff rod stiffness)
K11 = E*I;
K22 = E*I;
nu = 0.30; 
G = E/(2*(1+nu));
K33 = G*J;
K12 = 0; K13 = 0; K23 = 0;

% ========================================================================
% DISK ROTATION CONTROL - Modify this section
% ========================================================================
fprintf('========================================\n');
fprintf('Disk Rotation Configuration\n');
fprintf('========================================\n');

% Option 1: No rotation (straight configuration)
% alpha = zeros(n+1,1);
% fprintf('Configuration: All disks at 0 degrees\n');

% Option 2: Single disk rotation
alpha = zeros(n+1,1);

fprintf('Configuration: Imported predicted angles (Disk01..Disk11)\n');

% Option 3: Multiple disk rotation (uncomment to use)
% alpha = zeros(n+1,1);
% alpha(3) = -pi/2;  % Disk 2 rotates -90 degrees
% alpha(6) = pi/2;   % Disk 5 rotates 90 degrees
% alpha(9) = pi/2;   % Disk 8 rotates 90 degrees
% fprintf('Configuration: Disks 2, 5, 8 rotate\n');

% Option 4: Linear gradient rotation (uncomment to use)
% alpha = linspace(0, pi/2, n+1)';
% fprintf('Configuration: Linear gradient from 0 to 90 degrees\n');

% Option 5: Sinusoidal rotation pattern (uncomment to use)
% alpha = (pi/4) * sin(linspace(0, 2*pi, n+1))';
% fprintf('Configuration: Sinusoidal rotation pattern\n');

% Display rotation angles
fprintf('\nDisk rotation angles (degrees):\n');
for i = 1:n+1
    fprintf('  Disk %d: %.6f°\n', i-1, rad2deg(alpha(i)));
end
fprintf('(Initial/default values before optional JSON override.)\n');
fprintf('========================================\n\n');

% ========================================================================
% Remaining parameters (tendon, gravity, masses)
% ========================================================================
Rrad = 0.008;  % tendon radius from backbone (m)
Lact = 0.005;  % actuation length (m), imported from predictor
mL = 0.002 * ones(n,1);  % disk masses
g = -9.81;  % gravity

% Optional runtime override from prediction JSON
if exist('pred_json_path', 'var') && ~isempty(pred_json_path) && exist(pred_json_path, 'file')
    cfg = jsondecode(fileread(pred_json_path));
    pred_source_path = pred_json_path;

    if isfield(cfg, 'angles_deg') && numel(cfg.angles_deg) == (n+1)
        alpha = deg2rad(cfg.angles_deg(:));
        fprintf('Loaded angles from prediction JSON: %s\n', pred_json_path);
    else
        warning('Prediction JSON missing valid angles_deg (length %d expected). Keep current alpha.', n+1);
    end

    if isfield(cfg, 'Lact_m')
        Lact = cfg.Lact_m;
        fprintf('Loaded Lact from prediction JSON: %.6f m\n', Lact);
    else
        warning('Prediction JSON missing Lact_m. Keep current Lact.');
    end

    if isfield(cfg, 'target_cm') && numel(cfg.target_cm) == 3
        target_cm = cfg.target_cm(:);
        has_target = true;
    end
    if isfield(cfg, 'target_orientation_unit') && numel(cfg.target_orientation_unit) == 3
        target_orientation_unit = cfg.target_orientation_unit(:);
        nori = norm(target_orientation_unit);
        if nori > eps
            target_orientation_unit = target_orientation_unit / nori;
        end
    end

    % Called from prediction pipeline: default to no plotting for speed
    do_plot = false;
end

if ~isempty(pred_source_path)
    fprintf('\nEffective disk rotation angles after JSON override (degrees):\n');
    for i = 1:n+1
        fprintf('  Disk %d: %.6f°\n', i-1, rad2deg(alpha(i)));
    end
    fprintf('Effective Lact after JSON override: %.6f m\n\n', Lact);
end

% Calculate backbone mass
backbone_mass = rho*pi*r^2*sum(Llist);
mu = backbone_mass/sum(Llist);

% ========================================================================
% Elastic tendon parameters (nylon monofilament)
% The tendon is modeled as a linear spring in length:
%   E_tendon = 0.5 * k * (Ltendon - Ltarget)^2
% where Ltarget = sum(Llist) - Lact.
% ========================================================================
tendon_E = 1.5e9;          % Pa
tendon_d = 0.00045;        % m
tendon_A = pi*tendon_d^2/4;
tendon_L0 = sum(Llist) - Lact;
tendon_k = tendon_E * tendon_A / tendon_L0;

fprintf('Elastic tendon energy model:\n');
fprintf('  - E: %.3g Pa\n', tendon_E);
fprintf('  - d: %.6f m\n', tendon_d);
fprintf('  - A: %.3e m^2\n', tendon_A);
fprintf('  - L0: %.6f m\n', tendon_L0);
fprintf('  - k: %.3f N/m\n\n', tendon_k);

% Initial guess
k0 = 0.1*ones(3,n);
x0 = k0(:);

% Solver options
opts = optimoptions('fsolve','Display','iter','FunctionTolerance',1e-10,...
    'StepTolerance',1e-12, 'OptimalityTolerance',1e-10, ...
    'MaxIterations',400,'Algorithm','levenberg-marquardt');

% Solve for k that makes total energy gradient zero
fprintf('Solving...\n');
solve_tic = tic;
[kSol, tensionSol, P, Rall, exitflag, xsol] = solve_tendon_pose_energy( ...
    Llist, Lact, alpha, K11, K12, K13, K22, K23, K33, Rrad, mL, g, tendon_k, x0, opts);
solve_time_s = toc(solve_tic);

% xsol is kept for compatibility with later analysis if needed
end_disk_ori = Rall(:, 3, end);
end_disk_ori = end_disk_ori / max(norm(end_disk_ori), eps);  % explicit unit vector

fprintf('\n========================================\n');
fprintf('Results\n');
fprintf('========================================\n');
fprintf('Exit flag: %d\n', exitflag);
fprintf('Tension (from tendon energy): %.4f N\n', tensionSol);
fprintf('End disk orientation unit vector: [%.6f, %.6f, %.6f]\n', ...
    end_disk_ori(1), end_disk_ori(2), end_disk_ori(3));
fprintf('========================================\n\n');

% Prepare for visualization (same as baseline demo)
K = kSol';
Lvec = Llist;
p0 = [0,0,0]';
R0 = eye(3);
% R0(3,3) = -1;  % Commented out - Z-axis now points upward (standard orientation)
N = 11;
tension = tensionSol;
disk_thickness = 0.001;

% Plot
if do_plot
    fprintf('Generating 3D visualization...\n');
    plot_tic = tic;
    figure('Name', 'Robot Configuration with Disk Rotation', 'Position', [100, 100, 900, 700]);
    [~,pDisk,pt] = plot_cosserat_multiseg(K, Lvec, p0, R0, N, Rrad, alpha, tension, disk_thickness);
    plot_time_s = toc(plot_tic);
    fprintf('✓ Visualization complete!\n');
else
    plot_time_s = NaN;
end

% ========================================================================
% Save disk positions to CSV file
% ========================================================================
fprintf('\nSaving disk positions to CSV...\n');
save_tic = tic;

% Create output folder if it doesn't exist
output_folder = 'Data_with_single_rotation';
if ~exist(output_folder, 'dir')
    mkdir(output_folder);
    fprintf('Created folder: %s\n', output_folder);
end

% Generate timestamp
timestamp = datestr(now, 'yyyymmdd_HHMMSS');

% Analyze alpha to identify rotating disks
rotating_disks = [];
rotation_angles = [];
rotation_dirs = {};
for i = 1:length(alpha)
    if abs(alpha(i)) > 1e-6  % Non-zero rotation
        disk_num = i - 1;  % Disk number (0-indexed)
        angle_deg = rad2deg(alpha(i));
        rotating_disks(end+1) = disk_num;
        rotation_angles(end+1) = abs(angle_deg);
        if angle_deg > 0
            rotation_dirs{end+1} = 'CCW';  % Counter-clockwise
        else
            rotation_dirs{end+1} = 'CW';   % Clockwise
        end
    end
end

% Lact in mm (keep full precision for reporting)
Lact_mm = Lact * 1000;

% Generate a short filename to avoid Windows path-length failures.
% Detailed angle values are already printed to console and can be stored in eval JSON.
filename = sprintf('%s/disk_pos_%s_Lact%.3fmm.csv', ...
    output_folder, timestamp, Lact_mm);

% Prepare CSV data
% P is 3×(n+1) matrix: each column is [x; y; z] for one disk
num_disks = size(P, 2);

% Create header (timing columns are reserved for summary row)
header = 'Record_Type,Disk_Number,X(cm),Y(cm),Z(cm),EndDisk_OriX,EndDisk_OriY,EndDisk_OriZ,Solve_Time_s,Plot_Time_s,CSV_Save_Time_s,Total_Time_s';

% Write to file
[fid, msg] = fopen(filename, 'w');
if fid < 0
    error('Failed to open CSV for writing: %s\nReason: %s', filename, msg);
end
fprintf(fid, '%s\n', header);

for i = 1:num_disks
    disk_num = i - 1;  % Disk numbering starts from 0
    x_cm = P(1, i) * 100;  % Convert to cm
    y_cm = P(2, i) * 100;
    z_cm = P(3, i) * 100;
    fprintf(fid, 'Disk,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,,,,\n', ...
        disk_num, x_cm, y_cm, z_cm, end_disk_ori(1), end_disk_ori(2), end_disk_ori(3));
end

fclose(fid);
save_time_s = toc(save_tic);

fprintf('✓ Data saved to: %s\n', filename);
fprintf('\nFile details:\n');
fprintf('  - Folder: %s\n', output_folder);
fprintf('  - Timestamp: %s\n', timestamp);
if isempty(rotating_disks)
    fprintf('  - Rotation: None\n');
else
    fprintf('  - Rotating disks:\n');
    for i = 1:length(rotating_disks)
        fprintf('      Disk %d: %.6f° (%s)\n', ...
            rotating_disks(i), rotation_angles(i), rotation_dirs{i});
    end
end
fprintf('  - Actuation: %.6f mm\n', Lact_mm);
fprintf('  - Total disks recorded: %d\n', num_disks);

% Forward result + optional target error
end_point_cm = P(:, end) * 100;
fprintf('\nForward result:\n');
fprintf('  End point (cm): [%.6f, %.6f, %.6f]\n', end_point_cm(1), end_point_cm(2), end_point_cm(3));
fprintf('  End orientation unit: [%.6f, %.6f, %.6f]\n', end_disk_ori(1), end_disk_ori(2), end_disk_ori(3));

pos_error_cm = NaN;
ori_angle_error_deg = NaN;
if has_target
    pos_error_cm = norm(end_point_cm - target_cm);
    fprintf('  Target point (cm): [%.6f, %.6f, %.6f]\n', target_cm(1), target_cm(2), target_cm(3));
    fprintf('  Position error (cm): %.6f\n', pos_error_cm);

    if ~isempty(target_orientation_unit)
        d = dot(end_disk_ori, target_orientation_unit);
        d = max(min(d, 1.0), -1.0);
        ori_angle_error_deg = rad2deg(acos(d));
        fprintf('  Target orientation unit: [%.6f, %.6f, %.6f]\n', ...
            target_orientation_unit(1), target_orientation_unit(2), target_orientation_unit(3));
        fprintf('  Orientation angle error (deg): %.6f\n', ori_angle_error_deg);
    end
end

% Save forward-eval summary if prediction JSON was provided
if ~isempty(pred_source_path)
    [pred_dir, pred_name, ~] = fileparts(pred_source_path);
    eval_path = fullfile(pred_dir, [pred_name, '_forward_eval.json']);
    eval_fid = fopen(eval_path, 'w');
    P_cm = P * 100;  % all disk positions in cm, columns are disk0..diskN
    fprintf(eval_fid, '{\n');
    fprintf(eval_fid, '  "source_prediction_json": "%s",\n', strrep(pred_source_path, '\', '\\'));
    fprintf(eval_fid, '  "exitflag": %d,\n', exitflag);
    fprintf(eval_fid, '  "Lact_m": %.10f,\n', Lact);
    fprintf(eval_fid, '  "solve_time_s": %.10f,\n', solve_time_s);
    if isnan(plot_time_s)
        fprintf(eval_fid, '  "plot_time_s": null,\n');
    else
        fprintf(eval_fid, '  "plot_time_s": %.10f,\n', plot_time_s);
    end
    fprintf(eval_fid, '  "save_time_s": %.10f,\n', save_time_s);
    fprintf(eval_fid, '  "end_point_cm": [%.10f, %.10f, %.10f],\n', end_point_cm(1), end_point_cm(2), end_point_cm(3));
    fprintf(eval_fid, '  "end_orientation_unit": [%.10f, %.10f, %.10f],\n', ...
        end_disk_ori(1), end_disk_ori(2), end_disk_ori(3));
    fprintf(eval_fid, '  "disk_positions_cm": [\n');
    for k = 1:size(P_cm, 2)
        if k < size(P_cm, 2)
            fprintf(eval_fid, '    [%.10f, %.10f, %.10f],\n', P_cm(1, k), P_cm(2, k), P_cm(3, k));
        else
            fprintf(eval_fid, '    [%.10f, %.10f, %.10f]\n', P_cm(1, k), P_cm(2, k), P_cm(3, k));
        end
    end
    fprintf(eval_fid, '  ],\n');
    if has_target
        fprintf(eval_fid, '  "target_point_cm": [%.10f, %.10f, %.10f],\n', target_cm(1), target_cm(2), target_cm(3));
        fprintf(eval_fid, '  "position_error_cm": %.10f,\n', pos_error_cm);
        if ~isnan(ori_angle_error_deg)
            fprintf(eval_fid, '  "target_orientation_unit": [%.10f, %.10f, %.10f],\n', ...
                target_orientation_unit(1), target_orientation_unit(2), target_orientation_unit(3));
            fprintf(eval_fid, '  "orientation_angle_error_deg": %.10f\n', ori_angle_error_deg);
        else
            fprintf(eval_fid, '  "orientation_angle_error_deg": null\n');
        end
    else
        fprintf(eval_fid, '  "position_error_cm": null,\n');
        fprintf(eval_fid, '  "orientation_angle_error_deg": null\n');
    end
    fprintf(eval_fid, '}\n');
    fclose(eval_fid);
    fprintf('Forward eval summary saved: %s\n', eval_path);
end

total_time_s = toc(script_tic);

% Append timing summary into the same CSV
if isnan(plot_time_s)
    plot_time_str = '';
else
    plot_time_str = sprintf('%.6f', plot_time_s);
end
[fid_t, msg_t] = fopen(filename, 'a');
if fid_t < 0
    warning('Failed to append timing summary to CSV: %s\nReason: %s', filename, msg_t);
else
    fprintf(fid_t, 'TimingSummary,,,,,,,,%.6f,%s,%.6f,%.6f\n', ...
        solve_time_s, plot_time_str, save_time_s, total_time_s);
    fclose(fid_t);
end

fprintf('\nTiming summary:\n');
fprintf('  Solve time: %.6f s\n', solve_time_s);
if ~isnan(plot_time_s)
    fprintf('  Plot time: %.6f s\n', plot_time_s);
else
    fprintf('  Plot time: skipped (do_plot=false)\n');
end
fprintf('  CSV save time: %.6f s\n', save_time_s);
fprintf('  Total script time: %.6f s\n', total_time_s);

fprintf('\nProgram completed!\n');

% ========================================================================
% Additional Notes
% ========================================================================
% IMPORTANT NOTES:
% 1. alpha(i) controls disk (i-1) rotation angle (radians)
%    - alpha(1) = disk 0 (base)
%    - alpha(2) = disk 1
%    - ...
%    - alpha(n+1) = disk n
%
% 2. Positive angle = counter-clockwise rotation (when looking along +z)
%
% 3. Even with Lact = 0 (no actuation), non-zero alpha will cause
%    pre-curvature because the model assumes fixed cable length
%
% 4. Typical rotation range: -π to π (-180° to 180°)
%
% 5. To convert degrees to radians: angle_rad = deg2rad(angle_deg)
%    Example: alpha(5) = deg2rad(45);  % 45 degrees
%
% ========================================================================
