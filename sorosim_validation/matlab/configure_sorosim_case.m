function S = configure_sorosim_case(S, params, angles_deg, tip_force_robot_n)
%CONFIGURE_SOROSIM_CASE Apply guide rotations and an external terminal load.
angles_deg = reshape(double(angles_deg), 1, []);
assert(numel(angles_deg) == 10, 'Expected ten moving-disk angles.');
tip_force_robot_n = reshape(double(tip_force_robot_n), 3, 1);

theta_nodes = params.tendon_rest_azimuth_rad + ...
    [0, deg2rad(angles_deg)];
S.CableFunction.dc_fn{1, 1} = @(s) tendon_offset_piecewise(s, theta_nodes, params);
S.CableFunction.dcp_fn{1, 1} = @(s) tendon_offset_derivative(s, theta_nodes, params);

disk_weight_sorosim = [params.disk_mass_kg * params.gravity_m_s2; 0; 0];
tip_force_sorosim = params.sorosim_to_robot_rotation.' * tip_force_robot_n;
for disk_index = 1:10
    force = disk_weight_sorosim;
    if disk_index == 10
        force = force + tip_force_sorosim;
    end
    S.Fp_vec{disk_index} = [0; 0; 0; force];
end
S = S.Update();
end

