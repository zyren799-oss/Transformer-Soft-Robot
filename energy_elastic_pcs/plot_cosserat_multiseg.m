function [Pall,pDisk,pt] = plot_cosserat_multiseg(K, Lvec, p0, R0, N, Rrad, alpha, tension, disk_thickness)
% plot_cosserat_multiseg
% K      : Nseg x 3 matrix, each row = [k1 k2 k3] for a segment
% Lvec   : Nseg x 1 segment lengths
% p0,R0  : base pose
% N      : points per segment (default 200)
% Rrad   : disk/tendon radius (optional)
% alpha  : (Nseg+1)x1 disk angles for tendon hole, alpha(1)=base disk
% tension: scalar, for drawing arrow (optional)
% disk_thickness: scalar thickness for 3D disks (optional, default 0.02*Rrad)
%
% Returns: end_eff = final tip position (3x1)

if nargin < 5 || isempty(N), N = 200; end
if nargin < 4 || isempty(R0), R0 = eye(3); end
if nargin < 3 || isempty(p0), p0 = [0;0;0]; end

Nseg = size(K,1);
if numel(Lvec) ~= Nseg
    error('Lvec must have length Nseg (number of rows of K).');
end

if nargin < 7 || isempty(alpha)
    alpha = zeros(Nseg+1,1);
end
if numel(alpha) ~= Nseg+1
    error('alpha must be length Nseg+1 (one per disk, including base).');
end

if nargin < 9 || isempty(disk_thickness)
    if nargin >= 6 && ~isempty(Rrad)
        disk_thickness = 0.02 * Rrad;  % sensible default
    else
        disk_thickness = 0.01;
    end
end

epsw = 1e-10;

% ---- global storage for full centerline
Pall = zeros(3, Nseg*N);
idx = 1;

% ---- store disk poses at joints (base + each segment tip)
pDisk = zeros(3, Nseg+1);
RDisk = zeros(3, 3, Nseg+1);
pDisk(:,1) = p0;
RDisk(:,:,1) = R0;

% ---- marching initial conditions
p_curr = p0;
R_curr = R0;

% ---- plot setup
figure; hold on; grid on; axis equal;
xlabel('x'); ylabel('y'); zlabel('z');
title('Multi-segment Cosserat centerline + 3D disks + tendon');
% 反转y轴和z轴显示方向（不影响实际计算）
set(gca, 'YDir', 'reverse', 'ZDir', 'reverse');

for seg = 1:Nseg
    k1 = K(seg,1); k2 = K(seg,2); k3 = K(seg,3);
    L  = Lvec(seg);

    u = [k1;k2;k3];
    uhat = [  0   -k3   k2;
             k3    0   -k1;
            -k2   k1    0 ];
    w = norm(u);
    v = [0;0;1];

    sgrid = linspace(0, L, N);
    Pseg = zeros(3, N);

    for i = 1:N
        s = sgrid(i);

        if w < epsw
            p = p_curr + R_curr*(s*v);
        else
            A1 = s;
            A2 = (1 - cos(w*s))/w^2;
            A3 = s/w^2 - sin(w*s)/w^3;

            p = p_curr + R_curr*(A1*v + A2*(uhat*v) + A3*(uhat*(uhat*v)));
        end

        Pseg(:,i) = p;
    end

    % tip pose at s=L
    pL = Pseg(:,end);
    if w < epsw
        RL = R_curr;
    else
        RexpL = eye(3) + (sin(w*L)/w)*uhat + ((1-cos(w*L))/w^2)*(uhat*uhat);
        RL = R_curr * RexpL;
    end

    % append segment points (avoid duplicating the joint point except first seg)
    if seg == 1
        Pall(:, idx:idx+N-1) = Pseg;
        idx = idx + N;
    else
        Pall(:, idx:idx+N-2) = Pseg(:,2:end);
        idx = idx + (N-1);
    end

    % save disk pose at segment tip
    pDisk(:,seg+1) = pL;
    RDisk(:,:,seg+1) = RL;

    % advance initial conditions
    p_curr = pL;
    R_curr = RL;
end

% trim unused prealloc space
Pall = Pall(:,1:idx-1);

% ---- plot full centerline (thicker backbone)
plot3(Pall(1,:), Pall(2,:), Pall(3,:), 'LineWidth', 4);

% ---- plot all disks as 3D cylinders (red)
if nargin >= 6 && ~isempty(Rrad)
    for j = 1:(Nseg+1)
        plot_disk_cyl(pDisk(:,j), RDisk(:,:,j), Rrad, disk_thickness);
    end
end

% ---- tendon polyline through all disks (piecewise)
if nargin >= 7 && ~isempty(alpha) && nargin >= 6 && ~isempty(Rrad)
    pt = zeros(3, Nseg+1);
    for j = 1:(Nseg+1)
        rt = [Rrad*cos(alpha(j)); Rrad*sin(alpha(j)); 0];
        pt(:,j) = pDisk(:,j) + RDisk(:,:,j)*rt;
    end

    plot3(pt(1,:), pt(2,:), pt(3,:),'LineWidth', 1);

    % % ---- tension arrow at base along first tendon segment
    % if nargin >= 8 && ~isempty(tension) && Nseg >= 1
    %     d = pt(:,2) - pt(:,1);
    %     dhat = d / (norm(d) + 1e-12);
    % 
    %     arrowScale = 0.2;                 % tune for your scene
    %     arrowLen   = max(0.02, arrowScale * tension);
    % 
    %     quiver3(pt(1,1), pt(2,1), pt(3,1), ...
    %             dhat(1)*arrowLen, dhat(2)*arrowLen, dhat(3)*arrowLen, ...
    %             0, 'LineWidth', 2, 'MaxHeadSize', 0.8);
    % 
    %     tip = pt(:,1) + dhat*arrowLen;
    %     text(tip(1), tip(2), tip(3), sprintf('T = %.3g', tension), ...
    %          'VerticalAlignment','bottom', 'FontSize', 10);
    % end
end

hold off;

end

% ---------- helper: plot a 3D disk (cylinder) in plane normal to local z-axis
function plot_disk_cyl(pc, Rc, radius, thickness)
n = 60;

% ---- cylinder surface
[X, Y, Z] = cylinder(radius, n);
Z = (Z - 0.5) * thickness;   % center at zero

pts_local = [X(:)'; Y(:)'; Z(:)'];
pts_world = pc + Rc * pts_local;

Xw = reshape(pts_world(1,:), size(X));
Yw = reshape(pts_world(2,:), size(Y));
Zw = reshape(pts_world(3,:), size(Z));

% ---- surface (red disk body)
surf(Xw, Yw, Zw, ...
    'FaceColor', 'r', ...
    'EdgeColor', 'none', ...     
    'LineWidth', 0.5, ...
    'FaceAlpha', 1.0);

% ---- top & bottom caps

t = linspace(0, 2*pi, n+1);
circle = [radius*cos(t);
          radius*sin(t);
          zeros(1,numel(t))];

top_local = circle + [0;0; thickness/2];
bot_local = circle + [0;0;-thickness/2];

top_world = pc + Rc*top_local;
bot_world = pc + Rc*bot_local;

fill3(top_world(1,:), top_world(2,:), top_world(3,:), ...
      'r', 'EdgeColor','k', 'LineWidth',0.5);

fill3(bot_world(1,:), bot_world(2,:), bot_world(3,:), ...
      'r', 'EdgeColor','k', 'LineWidth',0.5);

% ---- explicit rim outlines (extra crisp edges)
plot3(top_world(1,:), top_world(2,:), top_world(3,:), ...
      'k', 'LineWidth',1.2);

plot3(bot_world(1,:), bot_world(2,:), bot_world(3,:), ...
      'k', 'LineWidth',1.2);
% % after plotting
% view(60, -7); 
% axis vis3d 
% camproj('perspective');
% set(gcf, 'Renderer', 'painters');               % white background (optional)
% print(gcf, 'cosserat_plot', '-dsvg', '-painters');

end
