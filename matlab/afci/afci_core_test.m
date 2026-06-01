function afci_core_test()
% AFCI_CORE_TEST  数值核心自检（MATLAB / Octave 通用）。
% 不依赖 string/table/绘图，直接验证「特征提取 + LDA + 自动阈值」能分开 arc/normal，
% 同时验证稳健 CSV 读取与切窗。

cfg = afci_config();
cfg.Fs = 50000; cfg.doPlots = false;
Fs = cfg.Fs; f0 = cfg.mainsFreq;
rand('seed',1); randn('seed',1);

featNames = afci_extract_features([], cfg, true);
X = []; y = [];
for k = 1:12
    t = (0:round(Fs*0.08)-1)'/Fs;
    % normal 窗
    xn = sin(2*pi*f0*t) + 0.02*randn(size(t));
    wn = afci_segment(xn, cfg);
    for w=1:size(wn,2)
        X(end+1,:) = afci_extract_features(wn(:,w), cfg, false); y(end+1,1)=0; %#ok<AGROW>
    end
    % arc 窗
    xa = synth_arc(t, f0, Fs, 0.8);
    wa = afci_segment(xa, cfg);
    for w=1:size(wa,2)
        X(end+1,:) = afci_extract_features(wa(:,w), cfg, false); y(end+1,1)=1; %#ok<AGROW>
    end
end

res = afci_classify(X, y, featNames, 'core-test', cfg);
fprintf('\n核心测试: AUC=%.3f, 平衡正确率=%.1f%%\n', res.auc, 100*res.balancedAccuracy);
assert(res.auc > 0.9, '核心测试失败: AUC=%.3f', res.auc);

% 验证稳健 CSV 读取（无表头、空白分隔、含时间列）
tmp = [tempname '.txt'];
t = (0:999)'/Fs; sig = sin(2*pi*f0*t);
fid=fopen(tmp,'w'); fprintf(fid,'%.6f %.6f\n',[t sig]'); fclose(fid);
xx = afci_load_signal(tmp, cfg);
assert(numel(xx)==1000 && corr_(xx, sig) > 0.99, 'CSV 读取/选列失败');
delete(tmp);

fprintf('✅ 核心测试通过：算法能分开 arc/normal，CSV 读取正常。\n');
end

function x = synth_arc(t, f0, Fs, burst)
base = sin(2*pi*f0*t); x = base;
x(abs(base)<0.15) = x(abs(base)<0.15)*0.3;     % 过零平肩
n=numel(t); spc=round(Fs/f0);
for c=0:floor(n/spc)-1
    z=c*spc+1;
    for b=1:randi_(2,5)
        pos=z+randi_(1,round(spc*0.4)); len=randi_(3,12);
        idx=pos:min(n,pos+len-1);
        x(idx)=x(idx)+burst*sin(2*pi*(0.15*Fs)*t(idx)).*exp(-(0:numel(idx)-1)'/len);
    end
    idx=c*spc+1:min(n,(c+1)*spc); x(idx)=x(idx)*(0.85+0.3*rand);
end
x=x+0.03*randn(size(x));
end

function r=randi_(a,b), r=a+floor((b-a+1)*rand); end
function c=corr_(a,b)
a=a-mean(a); b=b-mean(b); c=sum(a.*b)/(sqrt(sum(a.^2))*sqrt(sum(b.^2))+eps);
end
