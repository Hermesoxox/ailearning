function [x, Fs] = afci_load_signal(path, cfg)
% AFCI_LOAD_SIGNAL  读取一个 csv/txt 波形文件，返回负载电流列向量 x
%   兼容：纯数值单列 / 含时间列的两列 / 带表头 / 逗号或空白分隔。
%   若检测到单调时间列且 cfg.timeColAuto=true，则据此反推真实 Fs。

Fs = cfg.Fs;

% 1) 先用 readmatrix（自动跳过表头/识别分隔符）
M = [];
try
    M = readmatrix(path);            % 新版本 MATLAB
catch
    M = [];
end
% 2) 兜底：dlmread / 手动解析
if isempty(M) || all(isnan(M(:)))
    M = robust_read(path);
end

% 去掉全是 NaN 的列（表头残留）
if ~isempty(M)
    goodCol = ~all(isnan(M),1);
    M = M(:, goodCol);
end
if isempty(M)
    error('无法解析为数值矩阵');
end

% 去掉含 NaN 的行
M = M(all(~isnan(M),2), :);
if isempty(M)
    error('解析后无有效数据行');
end

% 3) 选信号列
if size(M,2) == 1
    x = M(:,1);
else
    % 判断第 1 列是否为单调递增的时间列
    c1 = M(:,1);
    isTime = cfg.timeColAuto && all(diff(c1) > 0) && (max(c1)-min(c1) > 0);
    if isTime
        dt = median(diff(c1));
        if dt > 0
            Fs = 1/dt;              % 用时间列反推采样率
        end
        % 信号取方差最大的非时间列（通常就是电流）
        cand = M(:,2:end);
        [~, k] = max(var(cand,0,1));
        x = cand(:,k);
    else
        % 无时间列：取方差最大的列当电流
        [~, k] = max(var(M,0,1));
        x = M(:,k);
    end
end

x = double(x(:));
end

% ---- 手动稳健解析（逗号/空白/分号分隔，跳过非数字表头行）----
function M = robust_read(path)
fid = fopen(path,'r');
if fid < 0, error('打不开文件'); end
c = onCleanup(@() fclose(fid));
rows = {};
ncol = 0;
while true
    ln = fgetl(fid);
    if ~ischar(ln), break; end
    ln = strtrim(ln);
    if isempty(ln), continue; end
    parts = regexp(ln, '[,;\s]+', 'split');
    v = str2double(parts);
    if all(isnan(v)), continue; end   % 表头行
    rows{end+1} = v(:)'; %#ok<AGROW>
    ncol = max(ncol, numel(v));
end
M = NaN(numel(rows), ncol);
for i = 1:numel(rows)
    r = rows{i};
    M(i,1:numel(r)) = r;
end
end
