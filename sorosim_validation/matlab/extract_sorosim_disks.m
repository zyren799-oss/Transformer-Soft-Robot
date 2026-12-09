function output = extract_sorosim_disks(S, params, q, angles_deg)
%EXTRACT_SOROSIM_DISKS Return eleven disk poses and the routed tendon length.
g_all = S.FwdKinematics(q);
block_indices = [1, 3:7, 9:13];
positions_sorosim = zeros(3, 11);
rotations_sorosim = zeros(3, 3, 11);
for disk_index = 1:11
    row = 4 * (block_indices(disk_index) - 1) + 1;
    transform = g_all(row:row + 3, :);
    positions_sorosim(:, disk_index) = transform(1:3, 4);
    rotations_sorosim(:, :, disk_index) = transform(1:3, 1:3);
end

theta_nodes = params.tendon_rest_azimuth_rad + ...
    [0, deg2rad(reshape(double(angles_deg), 1, []))];
tendon_points_sorosim = zeros(3, 11);
for disk_index = 1:11
    local_offset = [0; params.tendon_radius_m * cos(theta_nodes(disk_index)); ...
        params.tendon_radius_m * sin(theta_nodes(disk_index))];
    tendon_points_sorosim(:, disk_index) = positions_sorosim(:, disk_index) + ...
        rotations_sorosim(:, :, disk_index) * local_offset;
end

rotation = params.sorosim_to_robot_rotation;
output.positions_m = (rotation * positions_sorosim).';
output.rotations = zeros(3, 3, 11);
for disk_index = 1:11
    output.rotations(:, :, disk_index) = rotation * ...
        rotations_sorosim(:, :, disk_index) * rotation.';
end
output.tip_direction = rotation * rotations_sorosim(:, 1, 11);
output.tip_direction = output.tip_direction / norm(output.tip_direction);
output.tendon_points_m = (rotation * tendon_points_sorosim).';
output.tendon_length_m = sum(vecnorm(diff(tendon_points_sorosim, 1, 2), 2, 1));
end

