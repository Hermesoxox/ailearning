function cfg = afci_config()
% AFCI_CONFIG  AFCI 拉弧分类的全部可调参数（集中在这里，便于实时调参）

cfg = struct();

%% —— 采集相关（★最重要：务必按你的实际采集设置）——
cfg.Fs         = 1e6;     % 采样率 (Hz)。★必须改成你的真实值！否则频域特征全错。
cfg.mainsFreq  = 50;      % 工频 (Hz)，国内 50，按需改 60。
cfg.timeColAuto = true;   % csv 若有 2 列且第 1 列单调递增，则当作时间列并据此反推 Fs。

%% —— 文件扫描 ——
cfg.fileExt    = {'.csv', '.txt'};   % 识别的扩展名
cfg.recursive  = true;               % 递归子目录
% 标签关键词（不区分大小写；命中 arc 词 -> 拉弧, 命中 normal 词 -> 正常）
cfg.arcKeywords    = {'arc','fault','弧','拉弧','故障'};
cfg.normalKeywords = {'normal','good','正常','负载'};
% 注：刻意不放英文 'load'，否则会和路径里的 'Downloads' 冲突导致全部误判为 normal。
% 材质关键词（用于「分材质各分一遍」）
cfg.matKeywords = { '钨', '钨'; ...
                    '钨', 'tungsten'; ...
                    '钨', 'w_'; ...
                    '铜', '铜'; ...
                    '铜', 'copper'; ...
                    '铜', 'cu_' };   % {显示名, 匹配关键词}；按命中顺序取第一个

%% —— 切窗 ——
cfg.cyclesPerWindow = 4;     % 每个分析窗包含多少个工频周期
cfg.windowOverlap   = 0.5;   % 窗重叠比例 0~1
cfg.maxWindows      = 40;    % 每个文件最多取多少窗（防止超长文件拖慢）
cfg.minSamples      = 0;     % 文件少于这么多点就跳过（0=不限制，下面会按 1 个周期兜底）

%% —— 特征：频带划分（相对 Fs 自动收口到奈奎斯特以内）——
cfg.hpCutoff   = 2e3;    % 高通截止 (Hz)：提取拉弧高频毛刺。建议 1k~5k 之间调。
cfg.hfBand     = [2e3, 100e3];   % 高频能量带 (Hz)，上限会被 0.45*Fs 截断
cfg.shoulderThreshFrac = 0.10;   % 过零「肩部」判定：低于周期峰值这个比例算近零

%% —— 分类 ——
cfg.standardize = true;  % 特征 z-score 标准化
cfg.lda         = true;  % 用 Fisher LDA 把多维压成 1 维分数
% 阈值搜索目标：'balanced'(平衡正确率) 或 'accuracy'(总正确率)
cfg.thresholdObjective = 'balanced';

%% —— 绘图 ——
cfg.doPlots = true;
end
