function wins = afci_segment(x, cfg)
% AFCI_SEGMENT  把一条波形切成多个「工频周期窗」，每列一个窗
%   窗长 = cyclesPerWindow 个工频周期，按 windowOverlap 重叠，最多 maxWindows 个。

x = x(:);
spc = max(1, round(cfg.Fs / cfg.mainsFreq));      % samples per mains cycle
winLen = max(spc, cfg.cyclesPerWindow * spc);
N = numel(x);

if N <= winLen
    % 文件比一个窗还短：整段当一个窗（补到偶数长度便于 FFT）
    wins = x;
    return;
end

step = max(1, round(winLen * (1 - cfg.windowOverlap)));
starts = 1:step:(N - winLen + 1);
if numel(starts) > cfg.maxWindows
    % 均匀抽取 maxWindows 个窗，覆盖整段
    idx = round(linspace(1, numel(starts), cfg.maxWindows));
    starts = starts(unique(idx));
end

wins = zeros(winLen, numel(starts));
for i = 1:numel(starts)
    s = starts(i);
    wins(:,i) = x(s : s+winLen-1);
end
end
