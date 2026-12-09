function derivative = tendon_offset_derivative(s, theta_nodes, params)
%TENDON_OFFSET_DERIVATIVE Spatial derivative of the guide-hole route.
nodes = params.tendon_radius_m * [cos(theta_nodes); sin(theta_nodes)];
s = min(max(double(s), 0), params.total_length_m);
segment = min(floor(s / params.segment_length_m) + 1, 10);
derivative = [0; (nodes(:, segment + 1) - nodes(:, segment)) / ...
    params.segment_length_m];
end

