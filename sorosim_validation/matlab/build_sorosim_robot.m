function [S, params] = build_sorosim_robot()
%BUILD_SOROSIM_ROBOT Build the independent GVS/Cosserat validation model.
%
% The saved SoRoSim soft-manipulator example supplies a fully initialized
% linkage object.  This function replaces its geometry and material data
% with the continuum-arm parameters used by the 1003 model and places the
% eleven disk stations exactly on the spatial integration grid.

matlab_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(matlab_dir);
sorosim_dir = fullfile(project_dir, 'third_party', 'SoRoSim', ...
    'Differentiable_SoRoSim');
compat_dir = fullfile(matlab_dir, 'compat');
addpath(genpath(sorosim_dir));
addpath(compat_dir, '-begin');

template_file = fullfile(sorosim_dir, 'Examples', 'SoftManipulator', ...
    'SoftManipulator.mat');
template = load(template_file, 'S1');
S = template.S1;

params.total_length_m = 0.270;
params.segment_length_m = 0.027;
params.backbone_radius_m = 0.0005;
params.young_modulus_pa = 50.0e9;
params.poisson_ratio = 0.30;
params.niti_density_kg_m3 = 6450.0;
params.disk_mass_kg = 0.002;
params.gravity_m_s2 = 9.81;
params.tendon_radius_m = 0.008;
params.tendon_stiffness_n_m = 4500.0;
params.tendon_rest_azimuth_rad = -0.5005607718276045;
params.sorosim_to_robot_rotation = [0 1 0; 0 0 1; 1 0 0];

link = S.VLinks(1);
link.ld = {params.total_length_m / 2, params.total_length_m / 2};
link.r = {@(x) params.backbone_radius_m + 0*x, ...
          @(x) params.backbone_radius_m + 0*x};
link.E = params.young_modulus_pa;
link.Poi = params.poisson_ratio;
link.Rho = params.niti_density_kg_m3;
link.Eta = 0;

% Six stations in each half put disks 0..5 and 5..10 at exact nodes.
xs = linspace(0, 1, 6).';
unit_weights = [0.1; 0.2; 0.2; 0.2; 0.2; 0.1];
for rod_index = 2:3
    rod = S.CVRods{1}(rod_index);
    rod.nip = numel(xs);
    rod.Xs = xs;
    rod.Ws = link.ld{rod_index - 1} * unit_weights;
    rod.UpdatePhis();
    rod.UpdateXi_star();
    rod.UpdateMEG();
end

% SoRoSim's local +X is the backbone direction.  It is mapped to Robot +Z,
% which points downward for the hanging arm.
S.g_ini = eye(4);
S.Gravity = true;
S.G = [0; 0; 0; params.gravity_m_s2; 0; 0];

% Ten 2 g guide disks.  Disk stations are one-based in the physical robot;
% disk 1 is at s=0.027 m and disk 10 is at the terminal station.
S.np = 10;
S.LocalWrench = false(10, 1);
S.Fp_loc = cell(10, 1);
S.Fp_vec = cell(10, 1);
for disk_index = 1:10
    if disk_index <= 5
        division = 1;
        local_x = disk_index / 5;
    else
        division = 2;
        local_x = (disk_index - 5) / 5;
    end
    S.Fp_loc{disk_index} = [1, division, local_x];
    S.Fp_vec{disk_index} = [0; 0; 0; ...
        params.disk_mass_kg * params.gravity_m_s2; 0; 0];
end

% Initialize the active tendon on the reference azimuth.  Five unused
% template tendons remain present with zero force to avoid changing the
% linkage's precomputed actuator indexing.
theta_nodes = params.tendon_rest_azimuth_rad * ones(1, 11);
S.CableFunction.dc_fn{1, 1} = @(s) tendon_offset_piecewise(s, theta_nodes, params);
S.CableFunction.dcp_fn{1, 1} = @(s) tendon_offset_derivative(s, theta_nodes, params);
S.Sdiv(1, 1) = 1;
S.Ediv(1, 1) = 2;
S = S.Update();

expected_sig = 13; % joint + 6 nodes in each half (middle node duplicated)
assert(S.nsig == expected_sig, 'Unexpected SoRoSim significant-point count.');
assert(all(S.Fp_sig(:).' == [3:7, 9:13]), ...
    'Disk point loads were not assigned to the expected stations.');
end

