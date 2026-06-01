function files = afci_scan_files(rootDir, cfg)
% AFCI_SCAN_FILES  递归扫描 rootDir，返回带标签与材质的文件结构数组
%   files(i): .path .relpath .label(1=arc,0=normal,NaN=未知) .material(string)

list = {};
list = recurse(rootDir, cfg, list);

files = struct('path',{},'relpath',{},'label',{},'material',{});
for i = 1:numel(list)
    p = list{i};
    rel = strrep(p, [rootDir filesep], '');
    files(end+1).path = p;          %#ok<AGROW>
    files(end).relpath = rel;
    files(end).label    = detect_label(p, cfg);
    files(end).material = detect_material(p, cfg);
end
end

% ---- 递归收集匹配扩展名的文件 ----
function list = recurse(d, cfg, list)
items = dir(d);
for k = 1:numel(items)
    it = items(k);
    if strcmp(it.name,'.') || strcmp(it.name,'..'); continue; end
    full = fullfile(it.folder, it.name);
    if it.isdir
        if cfg.recursive
            list = recurse(full, cfg, list);
        end
    else
        [~,~,ext] = fileparts(it.name);
        if any(strcmpi(ext, cfg.fileExt))
            list{end+1} = full; %#ok<AGROW>
        end
    end
end
end

% ---- 按路径关键词判定 arc / normal ----
function lab = detect_label(p, cfg)
s = lower(p);
isArc = any(cellfun(@(k) afci_has(s, lower(k)), cfg.arcKeywords));
isNrm = any(cellfun(@(k) afci_has(s, lower(k)), cfg.normalKeywords));
if isArc && ~isNrm
    lab = 1;
elseif isNrm && ~isArc
    lab = 0;
elseif isArc && isNrm
    % 两者都命中：以更靠右(更接近文件名)的关键词为准
    lab = tieBreak(s, cfg);
else
    lab = NaN;
end
end

function lab = tieBreak(s, cfg)
posArc = lastHit(s, cfg.arcKeywords);
posNrm = lastHit(s, cfg.normalKeywords);
if posArc >= posNrm, lab = 1; else, lab = 0; end
end

function p = lastHit(s, kws)
p = 0;
for i = 1:numel(kws)
    idx = strfind(s, lower(kws{i}));
    if ~isempty(idx), p = max(p, max(idx)); end
end
end

% ---- 按路径关键词判定材质 ----
function m = detect_material(p, cfg)
s = lower(p);
for i = 1:size(cfg.matKeywords,1)
    if afci_has(s, lower(cfg.matKeywords{i,2}))
        m = cfg.matKeywords{i,1};      % char
        return;
    end
end
m = 'unknown';
end
