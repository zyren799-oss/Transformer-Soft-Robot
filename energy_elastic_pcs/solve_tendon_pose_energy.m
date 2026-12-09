function [kSol, tensionSol, P, Rall, exitflag, xsol, Ltendon] = solve_tendon_pose_energy( ...
    Llist, Lact, alpha, K11, K12, K13, K22, K23, K33, Rrad, mL, g, tendon_k, x0, opts)
% solve_tendon_pose_energy
% Shared solver utility for tendon-energy Cosserat scripts.
%
% Inputs:
%   Llist, Lact, alpha, K**, Rrad, mL, g, tendon_k: model parameters
%   x0   : initial guess vector (3*n x 1), optional
%   opts : fsolve options, optional
%
% Outputs:
%   kSol      : 3 x n solved curvature/torsion
%   tensionSol: tendon tension inferred from stretch
%   P, Rall   : node positions and rotations from strainspaceToNodes
%   exitflag  : fsolve exit flag
%   xsol      : raw solver variable
%   Ltendon   : tendon length at solution

n = numel(Llist);

if nargin < 15 || isempty(x0)
    x0 = 0.1 * ones(3*n, 1);
end
if nargin < 16 || isempty(opts)
    opts = optimoptions('fsolve', 'Display', 'off', ...
        'FunctionTolerance', 1e-10, ...
        'StepTolerance', 1e-12, ...
        'OptimalityTolerance', 1e-10, ...
        'MaxIterations', 400, ...
        'Algorithm', 'levenberg-marquardt');
end

fun = @(x) residualsN_full_tendon_energy(x, Llist, Lact, alpha, ...
    K11, K12, K13, K22, K23, K33, Rrad, mL, g, tendon_k);
[xsol, ~, exitflag] = fsolve(fun, x0, opts);

kSol = reshape(xsol(1:3*n), 3, n);
[~, Ltendon] = residualsN_full_tendon_energy(xsol, Llist, Lact, alpha, ...
    K11, K12, K13, K22, K23, K33, Rrad, mL, g, tendon_k);
tensionSol = tendon_k * (Ltendon - (sum(Llist) - Lact));

p0 = [0; 0; 0];
R0 = eye(3);
[P, Rall] = strainspaceToNodes(p0, R0, kSol, Llist(:).');
end
