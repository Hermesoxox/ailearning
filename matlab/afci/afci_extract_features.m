function out = afci_extract_features(x, cfg, namesOnly)
% AFCI_EXTRACT_FEATURES  从一个分析窗的负载电流提取拉弧判别特征
%   out = afci_extract_features(x, cfg, false)  -> 特征向量(行)
%   out = afci_extract_features([], cfg, true)  -> 特征名 cell 数组
%
% 特征都尽量做成「幅值/负载无关」(用比值、峰度、相关性)，
% 这样不同负载电流大小不会被误当成 arc/normal 差异。
%
% 拉弧在负载电流上的典型痕迹：
%   - 宽带高频毛刺（电弧重燃/熄灭）         -> hf_ratio, hf_band_ratio, sf
%   - 冲激性强（毛刺尖锐）                   -> hf_kurtosis, hf_crest
%   - 过零附近「平肩」/电流停滞              -> shoulder_ratio
%   - 周期间波形随机、不重复                 -> cycle_var
%   - 高频过零率高（噪声密）                 -> hf_zcr
%   - 高频包络起伏大                         -> hf_env_cv

names = {'hf_ratio','hf_band_ratio','hf_kurtosis','hf_crest', ...
         'shoulder_ratio','cycle_var','hf_zcr','hf_env_cv','spec_flatness'};

if nargin >= 3 && namesOnly
    out = names;
    return;
end

x = double(x(:));
x = x - mean(x);                    % 去直流
n = numel(x);
if n < 8
    out = zeros(1, numel(names));
    return;
end

Fs   = cfg.Fs;
nyq  = 0.45 * Fs;
hfLo = min(cfg.hpCutoff, nyq*0.9);
band = [min(cfg.hfBand(1), nyq*0.9), min(cfg.hfBand(2), nyq)];

% —— 频域：整段功率谱 ——
X   = fft(x);
P   = abs(X).^2;
f   = freq_axis(n, Fs);
pos = f >= 0;                       % 只看非负频率
fP  = f(pos); Pp = P(pos);
totalE = sum(Pp) + eps;

% 1) 高频能量占比 (> hpCutoff)
hfMask = fP >= hfLo;
hf_ratio = sum(Pp(hfMask)) / totalE;

% 2) 指定高频带能量占比
bMask = fP >= band(1) & fP <= band(2);
hf_band_ratio = sum(Pp(bMask)) / totalE;

% 9) 谱平坦度（白噪声->1，纯音->0）；拉弧宽带噪声偏大
Pn = Pp(fP > 0) + eps;
spec_flatness = exp(mean(log(Pn))) / mean(Pn);

% —— 时域高通分量（拉弧毛刺）——
hp = fft_filter(x, Fs, hfLo, Inf);
rms_hp = sqrt(mean(hp.^2)) + eps;

% 3) 高频峰度（冲激性）
hf_kurtosis = local_kurtosis(hp);

% 4) 高频波峰因数 crest = max/rms
hf_crest = max(abs(hp)) / rms_hp;

% 7) 高频过零率
hf_zcr = mean(abs(diff(sign(hp))) > 0);

% 8) 高频包络变异系数（起伏/均值）
env = fft_envelope(hp);
hf_env_cv = std(env) / (mean(env) + eps);

% 5) 过零「平肩」比例
shoulder_ratio = compute_shoulder(x, cfg);

% 6) 周期间波形不一致度 (1 - 平均相关)
cycle_var = compute_cycle_var(x, cfg);

out = [hf_ratio, hf_band_ratio, hf_kurtosis, hf_crest, ...
       shoulder_ratio, cycle_var, hf_zcr, hf_env_cv, spec_flatness];
out(~isfinite(out)) = 0;
end

% ================= 辅助函数（全部基础 MATLAB 实现）=================

function f = freq_axis(n, Fs)
% 带符号频率轴（Hz），与 fft 顺序一致
k = 0:n-1;
k(k > floor(n/2)) = k(k > floor(n/2)) - n;
f = k(:) * (Fs / n);
end

function y = fft_filter(x, Fs, fLo, fHi)
% 频域带通/高通（不依赖 Signal Toolbox）
n = numel(x);
X = fft(x);
f = abs(freq_axis(n, Fs));
mask = (f >= fLo) & (f <= fHi);
y = real(ifft(X .* mask));
end

function env = fft_envelope(x)
% 解析信号幅值包络（手写 hilbert，不依赖 Signal Toolbox）
n = numel(x);
X = fft(x);
h = zeros(n,1);
if mod(n,2) == 0
    h(1) = 1; h(n/2+1) = 1; h(2:n/2) = 2;
else
    h(1) = 1; h(2:(n+1)/2) = 2;
end
env = abs(ifft(X .* h));
end

function k = local_kurtosis(v)
v = v - mean(v);
s2 = mean(v.^2);
if s2 <= eps, k = 0; return; end
k = mean(v.^4) / (s2^2);     % 普通峰度，正态=3
end

function r = compute_shoulder(x, cfg)
% 拉弧时电流过零附近会出现「平肩」(电流被钳在近零)。
% 度量：电流幅值低于 (峰值 * frac) 的样本占比，减去理想正弦的同口径占比。
pk = max(abs(x)) + eps;
thr = cfg.shoulderThreshFrac * pk;
fracLow = mean(abs(x) < thr);
% 理想正弦中 |sin| < frac_amp 的时间占比 = (2/pi)*asin(frac)
fracSine = (2/pi) * asin(min(1, cfg.shoulderThreshFrac));
r = max(0, fracLow - fracSine);
end

function cv = compute_cycle_var(x, cfg)
% 把窗按工频周期切片，算相邻周期波形的平均相关，cv = 1 - meanCorr。
% 拉弧周期间随机不重复 -> 相关低 -> cv 高。
spc = max(2, round(cfg.Fs / cfg.mainsFreq));
ncyc = floor(numel(x) / spc);
if ncyc < 2, cv = 0; return; end
Cmat = reshape(x(1:ncyc*spc), spc, ncyc);   % 每列一个周期
corrs = zeros(ncyc-1,1);
for i = 1:ncyc-1
    corrs(i) = local_corr(Cmat(:,i), Cmat(:,i+1));
end
cv = 1 - mean(corrs);
if ~isfinite(cv), cv = 0; end
end

function c = local_corr(a, b)
a = a - mean(a); b = b - mean(b);
da = sqrt(sum(a.^2)); db = sqrt(sum(b.^2));
if da <= eps || db <= eps, c = 0; return; end
c = sum(a.*b) / (da*db);
end
