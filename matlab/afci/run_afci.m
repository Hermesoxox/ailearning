function results = run_afci(rootDir, cfg)
% RUN_AFCI  AFCI 拉弧/正常 负载电流分类主程序
%
%   results = run_afci(rootDir)
%   results = run_afci(rootDir, cfg)
%
% 功能
%   1. 递归遍历 rootDir 下（含「钨球头」「铜球头」等子文件夹）的所有 .csv/.txt 波形文件
%   2. 按文件名/子文件夹自动打标签：含 arc/弧/fault -> 拉弧；含 normal/正常/good -> 正常
%   3. 把每条波形切成若干「工频周期窗」，逐窗提取拉弧专用特征
%   4. 用 Fisher 线性判别(LDA) 把多维特征压成 1 维分数，自动搜索最佳阈值
%   5. 输出分离效果（AUC、混淆矩阵、错分文件清单）、特征表 CSV 和若干诊断图
%
% 用法（在 MATLAB 命令行）：
%   cd 到本文件所在目录，然后：
%       cfg = afci_config();          % 取默认参数
%       cfg.Fs = 1e6;                 % ★必须改成你的实际采样率(Hz)！
%       results = run_afci('/Users/你的用户名/Downloads', cfg);
%   其中 rootDir 填那个「同时包含 钨球头 和 铜球头 两个文件夹」的上层目录。
%
% 设计原则：纯基础 MATLAB 实现，不依赖 Signal/Statistics/Wavelet 等工具箱。
%
% 这是第一版，参数都集中在 afci_config.m，便于我们根据你的实跑结果实时调整。

if nargin < 2 || isempty(cfg)
    cfg = afci_config();
end
if nargin < 1 || isempty(rootDir)
    error('请提供 rootDir：包含「钨球头」「铜球头」文件夹的上层目录。');
end

fprintf('========== AFCI 拉弧分类 ==========\n');
fprintf('根目录: %s\n', rootDir);
fprintf('采样率 Fs = %g Hz, 工频 = %g Hz\n', cfg.Fs, cfg.mainsFreq);

%% 1) 扫描文件
files = afci_scan_files(rootDir, cfg);
if isempty(files)
    error(['在 %s 下没找到 .csv/.txt 文件。请确认路径，或在 cfg.fileExt 里加上你的扩展名。'], rootDir);
end
fprintf('共找到 %d 个数据文件。\n', numel(files));

%% 2) 逐文件加载 + 切窗 + 提取特征
rows = {};   % 每行 = 一个分析窗的特征 + 元信息
featNames = afci_extract_features([], cfg, true);  % 只取特征名

for i = 1:numel(files)
    f = files(i);
    if isnan(f.label)
        fprintf('  [跳过] 无法判定 arc/normal: %s\n', f.relpath);
        continue;
    end
    try
        x = afci_load_signal(f.path, cfg);
    catch ME
        fprintf('  [读取失败] %s (%s)\n', f.relpath, ME.message);
        continue;
    end
    if numel(x) < cfg.minSamples
        fprintf('  [太短跳过] %s (仅 %d 点)\n', f.relpath, numel(x));
        continue;
    end

    wins = afci_segment(x, cfg);          % 切成多个窗 (每列一个窗)
    for w = 1:size(wins,2)
        fv = afci_extract_features(wins(:,w), cfg, false);
        rows(end+1,:) = [{i, f.label, f.material}, num2cell(fv(:)')]; %#ok<AGROW>
    end
end

if isempty(rows)
    error('没有任何可用样本窗，无法分类。请检查数据格式与 Fs 设置。');
end

fileIdx  = cell2mat(rows(:,1));
y        = cell2mat(rows(:,2));         % 1 = arc, 0 = normal
material = rows(:,3);                   % cellstr：每个窗所属材质
X        = cell2mat(rows(:,4:end));     % 特征矩阵 (窗 x 特征)

fprintf('提取完成：%d 个分析窗 (arc=%d, normal=%d), 每窗 %d 个特征。\n', ...
    size(X,1), sum(y==1), sum(y==0), size(X,2));

%% 3) 训练 Fisher LDA + 自动阈值（先做「全部材质合并」）
[res_all, fig_all] = afci_classify(X, y, featNames, 'all materials', cfg);

%% 4) 再按材质各自分一遍（钨/铜 拉弧特征可能不同）
perMat = struct();
mats = unique(material);
for m = 1:numel(mats)
    sel = strcmp(material, mats{m});
    if numel(unique(y(sel))) < 2 || sum(sel) < 6
        continue;   % 该材质里 arc/normal 不全，跳过
    end
    fldName = afci_valid_name(mats{m});
    perMat.(fldName) = afci_classify(X(sel,:), y(sel), featNames, mats{m}, cfg);
end

%% 5) 文件级判决（窗投票）+ 错分清单
fileScore = res_all.score;             % 每个窗的 LDA 分数
files_report = afci_file_decision(fileIdx, y, fileScore, res_all.threshold, files);

%% 6) 保存特征表 CSV（手写，不依赖任何工具箱），便于复盘/喂回做调参
outCsv = fullfile(rootDir, 'afci_features.csv');
ok = afci_write_features(outCsv, X, y, material, fileIdx, featNames);
if ok
    fprintf('特征表已保存: %s\n', outCsv);
else
    outCsv = fullfile(pwd, 'afci_features.csv');
    afci_write_features(outCsv, X, y, material, fileIdx, featNames);
    fprintf('特征表已保存(当前目录): %s\n', outCsv);
end

results = struct();
results.config       = cfg;
results.X            = X;
results.y            = y;
results.material     = {material};
results.featNames    = {featNames};
results.overall      = res_all;
results.perMaterial  = perMat;
results.fileReport   = files_report;
results.figHandle    = fig_all;

afci_print_summary(res_all, files_report, perMat);
end
