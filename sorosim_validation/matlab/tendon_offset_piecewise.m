function offset = tendon_offset_piecewise(s, theta_nodes, params)
%TENDON_OFFSET_PIECEWISE Piecewise-linear guide-hole route in the rod frame.
nodes = params.tendon_radius_m * [cos(theta_nodes); sin(theta_nodes)];
[segment, fraction] = route_coordinate(s, params);
yz = (1 - fraction) * nodes(:, segment) + fraction * nodes(:, segment + 1);
offset = [0; yz];
end

function [segment, fraction] = route_coordinate(s, params)
s = min(max(double(s), 0), params.total_length_m);
coordinate = s / params.segment_length_m;
segment = min(floor(coordinate) + 1, 10);
fraction = coordinate - (segment - 1);
if s >= params.total_length_m
    segment = 10;
    fraction = 1;
end
end

