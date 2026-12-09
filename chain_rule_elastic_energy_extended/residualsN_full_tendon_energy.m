function [F, Ltendon] = residualsN_full_tendon_energy(x, Llist, Lact, alpha, ...
                             K11,K12,K13,K22,K23,K33, Rrad, mL, g, tendon_k)
% residualsN_full_tendon_energy
% Energy-based residual for a tendon with elastic stretch:
%   E_tendon = 0.5 * k_tendon * (Ltendon - Ltarget)^2
%   Ltarget  = sum(Llist) - Lact
% The residual F is the gradient of total energy w.r.t. all k parameters.

n = numel(Llist);
if numel(alpha) ~= n+1, error('alpha must be n+1'); end
mL = mL(:);
if numel(mL) ~= n, error('mL must be length n'); end

K = [K11 K12 K13;
     K12 K22 K23;
     K13 K23 K33];

% Unpack x into per-segment curvature/torsion k (3-by-n)
kVec = reshape(x(1:3*n), 3, n);

% Tendon offset in each disk's local frame
rvec = @(a) [Rrad*cos(a); Rrad*sin(a); 0];

% Disk positions and rotations (base + each segment tip)
pDisks = zeros(3, n+1);
RDisks = zeros(3,3, n+1);

pDisks(:,1) = [0;0;0];
RDisks(:,:,1) = eye(3);

% Allocate variations d(p)/d(k) and d(R)/d(k) for chain-rule propagation
nk = 3*n;
dp_dk = zeros(3, nk, n+1);        % dp_dk(:,:,j) = d pDisk_j / d kAll
dR_dk = zeros(3, 3, nk, n+1);     % dR_dk(:,:,:,j) = d RDisk_j / d kAll

% Forward propagate disk poses and their Jacobians along the chain
for i = 1:n
    p0 = pDisks(:,i);
    R0 = RDisks(:,:,i);
    k  = kVec(:,i);
    L  = Llist(i);

    % Local segment pose and analytic Jacobians
    [pL, RL, dpLdk, dRLdk] = oneSegmentPose_withJacob(p0, R0, k, L);

    pDisks(:,i+1) = pL;
    RDisks(:,:,i+1) = RL;

    % Chain-rule accumulation from upstream segments
    dp0 = dp_dk(:,:,i);
    dR0 = dR_dk(:,:,:,i);
    s = R0.' * (pL - p0);
    cols = (3*(i-1)+1):(3*i);

    % Convert local Jacobian into body frame to apply chain rule
    dsdk = R0.' * dpLdk;
    dpL = dp0;
    for q = 1:nk
        dpL(:,q) = dpL(:,q) + dR0(:,:,q) * s;
    end
    dpL(:,cols) = dpL(:,cols) + R0 * dsdk;
    dp_dk(:,:,i+1) = dpL;

    % Rotation propagation: RL = R0 * Rexp
    Rexp = R0.' * RL;
    dRexp_dk = zeros(3,3,3);
    for j = 1:3
        dRexp_dk(:,:,j) = R0.' * dRLdk(:,:,j);
    end

    dRL = zeros(3,3,nk);
    for q = 1:nk
        dRL(:,:,q) = dR0(:,:,q) * Rexp;
    end
    dRL(:,:,cols(1)) = dRL(:,:,cols(1)) + R0 * dRexp_dk(:,:,1);
    dRL(:,:,cols(2)) = dRL(:,:,cols(2)) + R0 * dRexp_dk(:,:,2);
    dRL(:,:,cols(3)) = dRL(:,:,cols(3)) + R0 * dRexp_dk(:,:,3);

    dR_dk(:,:,:,i+1) = dRL;
end

% Tendon points on each disk (position of the tendon hole)
pts = zeros(3, n+1);
dpts_dk = zeros(3, nk, n+1);

for j = 1:n+1
    r = rvec(alpha(j));
    pts(:,j) = pDisks(:,j) + RDisks(:,:,j) * r;

    dpt = dp_dk(:,:,j);
    dRj = dR_dk(:,:,:,j);
    for q = 1:nk
        dpt(:,q) = dpt(:,q) + dRj(:,:,q) * r;
    end
    dpts_dk(:,:,j) = dpt;
end

% --- Tendon segment lengths and total derivative ---
distSeg = zeros(n,1);
ddistSum_dk = zeros(1, nk);

for i = 1:n
    dvec = pts(:,i+1) - pts(:,i);
    di = norm(dvec);
    distSeg(i) = di;

    if di < 1e-12
        continue;
    end

    % Unit direction for this tendon segment
    ehat = (dvec.'/di);
    d_dvec = dpts_dk(:,:,i+1) - dpts_dk(:,:,i);
    ddistSum_dk = ddistSum_dk + ehat * d_dvec;
end

% Total tendon length and target length
Ltendon = sum(distSeg);
Ltarget = sum(Llist) - Lact;

% --- Gravity potential energy gradient ---
dEgrav_dk = zeros(1, nk);
for i = 1:n
    dEgrav_dk = dEgrav_dk + (mL(i) * g) * dp_dk(3,:,i+1);
end

% --- Elastic bending energy gradient ---
dEbend_dk = zeros(1,nk);
for i = 1:n
    cols = (3*(i-1)+1):(3*i);
    dEbend_dk(cols) = (K * kVec(:,i)).' * Llist(i);
end

% --- Tendon elastic energy gradient ---
tendon_term = tendon_k * (Ltendon - Ltarget);
dEtendon_dk = tendon_term * ddistSum_dk;

% --- Total energy gradient (residual) ---
dE_dk = dEbend_dk + dEtendon_dk + dEgrav_dk;

% --- residual vector ---
F = dE_dk.';
end
