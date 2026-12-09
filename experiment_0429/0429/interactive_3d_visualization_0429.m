% Interactive 3D visualization for 0429 dataset.
% Input file is expected in the same folder as this script.

clear; clc;

thisDir = fileparts(mfilename('fullpath'));
inputFile = fullfile(thisDir, 'all_transformed_3d_points_cm_for_matlab.txt');
if ~isfile(inputFile)
    % Fallback to the primary merged file if the matlab copy is absent.
    inputFile = fullfile(thisDir, 'all_transformed_3d_points_cm.txt');
end

tagFilter = ""; % Example: "parallel_0429"

seriesList = parseFile(inputFile);
if ~isempty(tagFilter)
    keep = false(1, numel(seriesList));
    for i = 1:numel(seriesList)
        keep(i) = contains(seriesList(i).source, tagFilter);
    end
    seriesList = seriesList(keep);
end

if isempty(seriesList)
    error("No valid series found in %s", inputFile);
end

[~, idx] = sortrows([string({seriesList.group})', string({seriesList.timeLabel})']);
seriesList = seriesList(idx);

fig = figure('Name', 'Interactive 3D Curves (0429)', 'Color', 'w', 'Position', [120, 80, 1450, 820]);
ax = axes(fig, 'Position', [0.06, 0.10, 0.60, 0.82]);
hold(ax, 'on'); grid(ax, 'on'); axis(ax, 'equal'); view(ax, 3);
set(ax, 'ZDir', 'reverse');
xlabel(ax, 'X (cm)'); ylabel(ax, 'Y (cm)'); zlabel(ax, 'Z (cm)');
title(ax, 'Transformed Relative 3D Curves (0429 small arm)');

rotate3d(fig, 'on');
zoom(fig, 'on');
pan(fig, 'on');

groups = unique(string({seriesList.group}), 'stable');
colors = lines(max(7, numel(groups)));
groupColor = containers.Map('KeyType', 'char', 'ValueType', 'any');
for i = 1:numel(groups)
    groupColor(char(groups(i))) = colors(i, :);
end

lineHandles = gobjects(1, numel(seriesList));
arrowHandles = gobjects(1, numel(seriesList));
groupRep = containers.Map('KeyType', 'char', 'ValueType', 'any');
allPts = [];
arrowLen = 2.5; % cm

for i = 1:numel(seriesList)
    s = seriesList(i);
    pts = s.points;
    allPts = [allPts; pts]; %#ok<AGROW>
    c = groupColor(s.group);

    h = plot3(ax, pts(:,1), pts(:,2), pts(:,3), ...
        'LineWidth', 2.0, ...
        'Color', c, ...
        'Marker', 'o', ...
        'MarkerSize', 6.0, ...
        'MarkerFaceColor', c, ...
        'MarkerEdgeColor', [0, 0, 0], ...
        'DisplayName', sprintf('%s | %s', formatGroupLabel(s.group), s.timeLabel));

    h.UserData.group = s.group;
    h.UserData.source = s.source;
    h.UserData.timeLabel = s.timeLabel;
    h.UserData.points = pts;
    lineHandles(i) = h;

    % End-effector direction from capture_meta.txt:
    % reverse of first column in rotation_matrix_new_frame.
    eeVec = readReversedFirstColumnVector(s.source);
    if ~isempty(eeVec)
        endPt = pts(end, :);
        ah = quiver3( ...
            ax, ...
            endPt(1), endPt(2), endPt(3), ...
            eeVec(1) * arrowLen, eeVec(2) * arrowLen, eeVec(3) * arrowLen, ...
            0, ...
            'Color', c, ...
            'LineWidth', 2.0, ...
            'MaxHeadSize', 1.5, ...
            'HandleVisibility', 'off' ...
        );
        ah.UserData.group = s.group;
        ah.UserData.source = s.source;
        ah.UserData.timeLabel = s.timeLabel;
        ah.UserData.eeVec = eeVec;
        arrowHandles(i) = ah;
    end

    if ~isKey(groupRep, s.group)
        groupRep(s.group) = h;
    end
end

if ~isempty(allPts)
    mn = min(allPts, [], 1);
    mx = max(allPts, [], 1);
    ct = (mn + mx) / 2;
    sp = max(mx - mn);
    if sp <= 0, sp = 1; end
    hr = sp / 2;
    xlim(ax, [ct(1)-hr, ct(1)+hr]);
    ylim(ax, [ct(2)-hr, ct(2)+hr]);
    zlim(ax, [ct(3)-hr, ct(3)+hr]);
end

lgHandles = gobjects(1, numel(groups));
lgLabels = strings(1, numel(groups));
for i = 1:numel(groups)
    g = char(groups(i));
    if isKey(groupRep, g)
        lgHandles(i) = groupRep(g);
    else
        c = groupColor(g);
        lgHandles(i) = plot3(ax, NaN, NaN, NaN, '-', 'LineWidth', 3, 'Color', c);
    end
    lgLabels(i) = formatGroupLabel(g);
end
legend(ax, lgHandles, cellstr(lgLabels), 'Location', 'eastoutside');

panel = uipanel(fig, 'Title', 'Group Visibility', 'FontWeight', 'bold', ...
    'Units', 'normalized', 'Position', [0.69, 0.10, 0.30, 0.82]);
allHandles = [lineHandles, arrowHandles];
for i = 1:numel(groups)
    y = 0.95 - (i - 1) * 0.08;
    if y < 0.02, break; end
    g = char(groups(i));
    uicontrol(panel, 'Style', 'checkbox', 'Units', 'normalized', ...
        'Position', [0.03, y, 0.95, 0.06], 'Value', 1, ...
        'String', formatGroupLabel(g), 'FontSize', 10, ...
        'Callback', @(src, ~) toggleGroup(src, g, allHandles));
end

dcm = datacursormode(fig);
set(dcm, 'Enable', 'on', 'UpdateFcn', @tipText);
disp("Ready: interactive MATLAB visualization for 0429.");
disp("Input data: " + string(inputFile));

%% -------- Local functions --------
function list = parseFile(path)
    txt = fileread(path);
    blocks = split(txt, repmat('=', 1, 100));
    list = struct('source', {}, 'group', {}, 'timeLabel', {}, 'points', {});
    srcPat = '^Source:\s*(.+)$';
    pPat = '^\s*Point\s+\d+:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]\s*$';

    for bi = 1:numel(blocks)
        lines = splitlines(strtrim(blocks{bi}));
        if isempty(lines), continue; end
        source = "";
        pts = zeros(0, 3);
        for i = 1:numel(lines)
            line = strtrim(lines{i});
            if strlength(line) == 0, continue; end
            m = regexp(line, srcPat, 'tokens', 'once');
            if ~isempty(m), source = string(m{1}); continue; end
            m = regexp(line, pPat, 'tokens', 'once');
            if ~isempty(m)
                pts = [pts; str2double(m{1}), str2double(m{2}), str2double(m{3})]; %#ok<AGROW>
            end
        end
        if strlength(source) > 0 && ~isempty(pts)
            list(end+1) = struct( ... %#ok<AGROW>
                'source', source, ...
                'group', parseGroup(source), ...
                'timeLabel', parseTimeLabel(source), ...
                'points', pts ...
            );
        end
    end
end

function g = parseGroup(source)
    parts = split(string(source), filesep);
    idx = find(parts == "manual_captures", 1, 'first');
    if ~isempty(idx) && idx > 1
        g = parts(idx - 1);
    else
        g = "unknown";
    end
end

function t = parseTimeLabel(source)
    t = "unknown_time";
    m = regexp(source, 'capture_(\d{8}_\d{6})', 'tokens', 'once');
    if isempty(m), return; end
    raw = string(m{1});
    try
        dt = datetime(raw, 'InputFormat', 'yyyyMMdd_HHmmss');
        t = string(datestr(dt, 'yyyy-mm-dd HH:MM:SS'));
    catch
        t = raw;
    end
end

function vec = readReversedFirstColumnVector(source)
    vec = [];
    src = char(source);
    [annoDir, ~, ~] = fileparts(src);
    captureDir = fileparts(annoDir);
    metaPath = fullfile(captureDir, 'capture_meta.txt');
    if ~isfile(metaPath)
        return;
    end

    txt = fileread(metaPath);
    m = regexp( ...
        txt, ...
        'rotation_matrix_new_frame:\s*\n\s*\[([^\]]+)\]\s*\n\s*\[([^\]]+)\]\s*\n\s*\[([^\]]+)\]', ...
        'tokens', 'once' ...
    );
    if isempty(m)
        return;
    end

    rows = zeros(3, 3);
    for i = 1:3
        nums = regexp(m{i}, '[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', 'match');
        if numel(nums) < 3
            return;
        end
        rows(i, :) = [str2double(nums{1}), str2double(nums{2}), str2double(nums{3})];
    end

    firstCol = rows(:, 1);
    vec = -firstCol;
    vec(2) = -vec(2);
    nrm = norm(vec);
    if nrm > 0
        vec = vec / nrm;
    end
end

function label = formatGroupLabel(group)
    g = string(group);
    if startsWith(g, "parallel")
        label = sprintf('%s (no rotation)', g);
        return;
    end

    parts = split(g, "_");
    nums = [];
    for i = 1:numel(parts)
        v = str2double(parts(i));
        if ~isnan(v)
            nums(end+1) = v; %#ok<AGROW>
        end
    end

    if ~isempty(nums) && nums(end) == 429
        nums(end) = [];
    end

    if isempty(nums) || mod(numel(nums), 2) ~= 0
        label = char(g);
        return;
    end

    segs = strings(1, numel(nums) / 2);
    k = 1;
    for i = 1:2:numel(nums)
        diskCode = nums(i);
        angle = nums(i + 1);
        disks = decodeDiskCode(diskCode);
        diskText = strjoin(arrayfun(@num2str, disks, 'UniformOutput', false), ",");
        segs(k) = sprintf("Disks %s:%+d", diskText, angle);
        k = k + 1;
    end
    label = sprintf('%s (%s deg)', g, strjoin(segs, " | "));
end

function disks = decodeDiskCode(code)
    s = char(string(code));
    disks = [];
    i = 1;
    while i <= length(s)
        if i < length(s)
            two = str2double(s(i:i+1));
            if ~isnan(two) && two >= 10 && two <= 11
                disks(end+1) = two; %#ok<AGROW>
                i = i + 2;
                continue;
            end
        end
        one = str2double(s(i));
        if ~isnan(one)
            disks(end+1) = one; %#ok<AGROW>
        end
        i = i + 1;
    end
    if isempty(disks)
        disks = code;
    end
end

function toggleGroup(src, groupName, handles)
    onoff = logical(src.Value);
    for i = 1:numel(handles)
        h = handles(i);
        if ~isgraphics(h), continue; end
        if strcmp(h.UserData.group, groupName)
            if onoff
                h.Visible = 'on';
            else
                h.Visible = 'off';
            end
        end
    end
end

function out = tipText(~, evt)
    pos = evt.Position;
    h = evt.Target;
    out = { ...
        sprintf('X: %.4f cm', pos(1)), ...
        sprintf('Y: %.4f cm', pos(2)), ...
        sprintf('Z: %.4f cm', pos(3)) ...
    };
    if isprop(h, 'UserData') && ~isempty(h.UserData)
        ud = h.UserData;
        out{end+1} = sprintf('Group: %s', ud.group);
        out{end+1} = sprintf('Time: %s', ud.timeLabel);
        if isfield(ud, 'points')
            d = ud.points - pos;
            [~, idx] = min(sum(d.^2, 2));
            out{end+1} = sprintf('Point index: %d', idx-1);
        end
        if isfield(ud, 'eeVec')
            out{end+1} = sprintf('EE dir: [%.3f, %.3f, %.3f]', ud.eeVec(1), ud.eeVec(2), ud.eeVec(3));
        end
    end
end

