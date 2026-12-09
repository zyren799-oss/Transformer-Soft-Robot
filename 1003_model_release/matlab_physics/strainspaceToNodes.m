function [P, Rall] = strainspaceToNodes(p0, R0, kappaTau, Llist)
% kappaTau: 3 x n  (rows are [k1; k2; k3] per segment)
% Llist:    1 x n or n x 1 segment lengths
% P:        3 x (n+1) node positions
% Rall:     3 x 3 x (n+1) node rotations

    v = [0;0;1];
    Llist = Llist(:).';
    n = size(kappaTau, 2);
    assert(numel(Llist) == n, 'Llist must have n elements.');

    P = zeros(3, n+1);
    Rall = zeros(3,3, n+1);

    P(:,1) = p0(:);
    Rall(:,:,1) = R0;

    for i = 1:n
        u = kappaTau(:,i);
        L = Llist(i);

        [pInc, Rinc] = oneSegmentIncrement(u, L, v);

        Ri = Rall(:,:,i);
        P(:,i+1) = P(:,i) + Ri * pInc;
        Rall(:,:,i+1) = Ri * Rinc;
    end
end

function [pInc, Rinc] = oneSegmentIncrement(u, L, v)
    k1 = u(1); k2 = u(2); k3 = u(3);

    uhat = [  0   -k3   k2;
             k3    0  -k1;
            -k2   k1    0 ];

    w = norm(u);
    I = eye(3);

    if w < 1e-12
        Rinc = I;
        pInc = v * L;
        return;
    end

    wL = w * L;

    % Rotation increment (Rodrigues on uhat)
    Rinc = I + (sin(wL)/w) * uhat + ((1 - cos(wL))/w^2) * (uhat*uhat);

    % "V" matrix for translation in body twist with v
    V = I*L + ((1 - cos(wL))/w^2) * uhat + ((wL - sin(wL))/w^3) * (uhat*uhat);

    pInc = V * v;
end
