function [result, q_seed] = solve_sorosim_case(S, params, pull_m, angles_deg, ...
    tip_force_robot_n, q_seed)
%SOLVE_SOROSIM_CASE Solve tendon tension and GVS static equilibrium.
if nargin < 6 || isempty(q_seed)
    q_seed = zeros(S.ndof, 1);
end
S = configure_sorosim_case(S, params, angles_deg, tip_force_robot_n);

statics_options = struct('magnifier', false, 'magnifierValue', 1);
solver_options = optimoptions('fsolve', 'Display', 'off', ...
    'Algorithm', 'trust-region-dogleg', ...
    'FunctionTolerance', 1e-9, 'StepTolerance', 1e-10, ...
    'MaxFunctionEvaluations', 50000, 'MaxIterations', 300);

target_without_extension = params.total_length_m - double(pull_m);
q_last = q_seed;
evaluation_count = 0;

    function state = evaluate_tension(tension_n, initial_q)
        action = zeros(S.nact, 1);
        % SoRoSim's cable generalized-force convention is negative for a
        % tensile pull (verified against the routed-length response).
        action(1) = -tension_n;
        objective = @(q) S.EquilibriumResidue(q, action, statics_options);
        [q_solution, residual, exitflag] = fsolve(objective, initial_q, solver_options);
        geometry = extract_sorosim_disks(S, params, q_solution, angles_deg);
        state.tension_n = tension_n;
        state.q = q_solution;
        state.geometry = geometry;
        state.equilibrium_residual_norm = norm(residual);
        state.equilibrium_exitflag = exitflag;
        state.length_residual_m = geometry.tendon_length_m - ...
            (target_without_extension + tension_n / params.tendon_stiffness_n_m);
        evaluation_count = evaluation_count + 1;
    end

low = evaluate_tension(0, q_last);
if low.length_residual_m <= 0
    best = low; % tendon is slack
else
    high_tension = 0.5;
    high = evaluate_tension(high_tension, low.q);
    while high.length_residual_m > 0 && high_tension < 256
        high_tension = 2 * high_tension;
        high = evaluate_tension(high_tension, high.q);
    end
    assert(high.length_residual_m <= 0, ...
        'Could not bracket the tendon-length equilibrium.');

    best = high;
    for iteration = 1:16
        midpoint = 0.5 * (low.tension_n + high.tension_n);
        if abs(midpoint - low.tension_n) < abs(high.tension_n - midpoint)
            initial_q = low.q;
        else
            initial_q = high.q;
        end
        middle = evaluate_tension(midpoint, initial_q);
        best = middle;
        if abs(middle.length_residual_m) < 1e-6
            break;
        elseif middle.length_residual_m > 0
            low = middle;
        else
            high = middle;
        end
    end
end

result.positions_m = best.geometry.positions_m;
result.tip_direction = best.geometry.tip_direction;
result.tendon_points_m = best.geometry.tendon_points_m;
result.tendon_length_m = best.geometry.tendon_length_m;
result.tension_n = best.tension_n;
result.length_residual_m = best.length_residual_m;
result.equilibrium_residual_norm = best.equilibrium_residual_norm;
result.equilibrium_exitflag = best.equilibrium_exitflag;
result.evaluation_count = evaluation_count;
result.pull_m = pull_m;
result.angles_deg = reshape(double(angles_deg), 1, []);
result.tip_force_robot_n = reshape(double(tip_force_robot_n), 1, 3);
q_seed = best.q;
end
