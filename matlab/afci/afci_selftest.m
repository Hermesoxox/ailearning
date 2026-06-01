function afci_selftest(tmpDir)
% AFCI_SELFTEST  生成合成的「拉弧/正常」负载电流 csv，跑通整条流水线做自检。
%   afci_selftest                 % 用临时目录
%   afci_selftest('/path/out')    % 指定目录（会建 钨球头/铜球头 两个子文件夹）
%
% 合成模型：
%   正常: 50Hz 正弦 + 少量白噪声
%   拉弧: 正弦 + 过零平肩(钳零) + 高频毛刺(随机重燃) + 周期间随机扰动
% 钨/铜两种材质给不同的毛刺强度，模拟材质差异。

if nargin < 1 || isempty(tmpDir)
    tmpDir = fullfile(tempdir, 'afci_selftest');
end
if exist(tmpDir,'dir'); rmdir(tmpDir,'s'); end
mkdir(tmpDir);

cfg = afci_config();
cfg.Fs = 50000;          % 自检用 50kHz
cfg.doPlots = false;     % 自检不弹图
Fs = cfg.Fs; f0 = cfg.mainsFreq;

rng(0);
materials = {'钨球头', 0.9; '铜球头', 0.6};   % {子目录名, 毛刺强度}
for mi = 1:size(materials,1)
    matDir = fullfile(tmpDir, materials{mi,1});
    mkdir(matDir);
    burst = materials{mi,2};
    for k = 1:6
        t = (0:round(Fs*0.2)-1)'/Fs;            % 0.2s = 10 个工频周期
        base = sin(2*pi*f0*t);
        % normal
        xn = base + 0.02*randn(size(t));
        write_csv(fullfile(matDir, sprintf('normal_%02d.csv',k)), t, xn);
        % arc
        xa = make_arc(t, f0, Fs, burst);
        write_csv(fullfile(matDir, sprintf('arc_%02d.csv',k)), t, xa);
    end
end

fprintf('合成数据已写入: %s\n', tmpDir);
results = run_afci(tmpDir, cfg);

% 自检断言：合并 AUC 应明显 > 0.9
assert(results.overall.auc > 0.9, '自检失败：AUC 过低 (%.3f)', results.overall.auc);
assert(sum([results.fileReport.misclassified]) == 0, '自检失败：存在错分文件');
fprintf('\n✅ 自检通过：AUC=%.3f, 文件级 0 错分。流水线工作正常。\n', results.overall.auc);
end

function x = make_arc(t, f0, Fs, burst)
base = sin(2*pi*f0*t);
% 过零平肩：把近零部分进一步钳小
x = base;
x(abs(base) < 0.15) = x(abs(base) < 0.15) * 0.3;
% 高频毛刺：在每个周期过零后随机几簇高频
n = numel(t);
spc = round(Fs/f0);
for c = 0:floor(n/spc)-1
    z = c*spc + 1;                      % 周期起点(近过零)
    nb = randi([2 5]);
    for b = 1:nb
        pos = z + randi(round(spc*0.4));
        len = randi([3 12]);
        idx = pos:min(n, pos+len-1);
        x(idx) = x(idx) + burst*(0.5+rand)*sin(2*pi*(0.15*Fs)*t(idx)).*exp(-(0:numel(idx)-1)'/len);
    end
end
% 周期间随机增益扰动
for c = 0:floor(n/spc)-1
    idx = c*spc+1 : min(n,(c+1)*spc);
    x(idx) = x(idx) * (0.85 + 0.3*rand);
end
x = x + 0.03*randn(size(x));
end

function write_csv(path, t, x)
M = [t, x];
% 用基础写法，兼容 Octave
fid = fopen(path,'w');
fprintf(fid, 'time,current\n');
fprintf(fid, '%.8g,%.8g\n', M');
fclose(fid);
end
