function [res, figH] = afci_classify(X, y, featNames, tag, cfg)
% AFCI_CLASSIFY  Fisher LDA + 自动阈值，把 arc/normal 分开并评估
%   X: 窗 x 特征, y: 1=arc 0=normal
%   res: 含 score/threshold/auc/acc/confusion/bestFeature 等
%   figH: 诊断图句柄

figH = [];
y = y(:);

% —— 标准化 ——
mu = mean(X,1); sd = std(X,0,1); sd(sd==0) = 1;
if cfg.standardize
    Xs = (X - mu) ./ sd;
else
    Xs = X;
end

% —— Fisher LDA：求投影方向 w ——
Xa = Xs(y==1,:); Xb = Xs(y==0,:);
m1 = mean(Xa,1); m0 = mean(Xb,1);
Sw = cov(Xa)*(size(Xa,1)-1) + cov(Xb)*(size(Xb,1)-1);
Sw = Sw + 1e-6*eye(size(Sw));        % 正则，防奇异
if cfg.lda
    w = Sw \ (m1 - m0)';
else
    [~, w] = max_single_feature(Xs, y);   % 退化为单特征
end
score = Xs * w;
% 让 arc 分数更大
if mean(score(y==1)) < mean(score(y==0))
    w = -w; score = -score;
end

% —— 自动阈值 ——
[thr, acc, bacc] = best_threshold(score, y, cfg.thresholdObjective);
pred = double(score >= thr);

% —— 评估 ——
TP = sum(pred==1 & y==1); FP = sum(pred==1 & y==0);
TN = sum(pred==0 & y==0); FN = sum(pred==0 & y==1);
confusion = [TP FN; FP TN];          % 行=真实[arc;normal], 列=预测[arc normal]
auc = roc_auc(score, y);
% 类间分离度（标准化分数的均值差 / 合并标准差）
sep = (mean(score(y==1)) - mean(score(y==0))) / (std(score) + eps);

% —— 单特征最佳（便于解释/给我看哪个特征最有用）——
[bestFeatIdx, bestFeatAuc] = best_single(X, y);

res = struct();
res.tag        = tag;
res.w          = w;
res.mu         = mu; res.sd = sd;
res.score      = score;
res.threshold  = thr;
res.pred       = pred;
res.accuracy   = acc;
res.balancedAccuracy = bacc;
res.auc        = auc;
res.separation = sep;
res.confusion  = confusion;
res.bestFeature.name = featNames{bestFeatIdx};
res.bestFeature.idx  = bestFeatIdx;
res.bestFeature.auc  = bestFeatAuc;
% LDA 各特征权重排名（标准化空间，可直接比大小）
[~, ord] = sort(abs(w), 'descend');
res.featureRanking = struct('name', {featNames(ord)}, 'weight', {w(ord)});

fprintf('\n[%s] 样本=%d (arc=%d/normal=%d)  AUC=%.3f  正确率=%.1f%%  平衡正确率=%.1f%%  分离度=%.2f\n', ...
    tag, numel(y), sum(y==1), sum(y==0), auc, 100*acc, 100*bacc, sep);
fprintf('  最有判别力的单特征: %s (单特征AUC=%.3f)\n', featNames{bestFeatIdx}, bestFeatAuc);

% —— 绘图 ——
if cfg.doPlots
    figH = make_plots(X, Xs, y, score, thr, featNames, res, tag);
end
end

% ================= 辅助 =================

function [thr, acc, bacc] = best_threshold(score, y, objective)
v = unique(score);
cand = [v(1)-eps; (v(1:end-1)+v(2:end))/2; v(end)+eps];
bestObj = -inf; thr = median(score); acc = 0; bacc = 0;
for t = cand'
    p = double(score >= t);
    a = mean(p == y);
    tpr = sum(p==1 & y==1)/max(1,sum(y==1));
    tnr = sum(p==0 & y==0)/max(1,sum(y==0));
    ba  = 0.5*(tpr+tnr);
    if strcmpi(objective,'balanced'), obj = ba; else, obj = a; end
    if obj > bestObj
        bestObj = obj; thr = t; acc = a; bacc = ba;
    end
end
end

function auc = roc_auc(score, y)
% Mann-Whitney U 估计 AUC
pos = score(y==1); neg = score(y==0);
if isempty(pos) || isempty(neg), auc = 0.5; return; end
all = [pos; neg];
[~, ord] = sort(all); r(ord) = 1:numel(all);
rPos = r(1:numel(pos));
auc = (sum(rPos) - numel(pos)*(numel(pos)+1)/2) / (numel(pos)*numel(neg));
auc = max(auc, 1-auc);   % 方向无关
end

function [idx, bestAuc] = best_single(X, y)
bestAuc = 0; idx = 1;
for j = 1:size(X,2)
    a = roc_auc(X(:,j), y);
    if a > bestAuc, bestAuc = a; idx = j; end
end
end

function [bestAuc, w] = max_single_feature(Xs, y)
[idx, bestAuc] = best_single(Xs, y);
w = zeros(size(Xs,2),1); w(idx) = 1;
end

function figH = make_plots(X, Xs, y, score, thr, featNames, res, tag)
figH = figure('Name', ['AFCI 分离 - ' tag], 'Color','w', 'Position',[100 100 1100 700]);

% (1) LDA 分数直方图
subplot(2,2,1); hold on;
edges = linspace(min(score), max(score), 30);
histogram(score(y==0), edges, 'FaceColor',[0.2 0.5 0.9], 'FaceAlpha',0.6);
histogram(score(y==1), edges, 'FaceColor',[0.9 0.3 0.2], 'FaceAlpha',0.6);
yl = ylim; plot([thr thr], yl, 'k--', 'LineWidth',1.5);
legend('normal','arc','阈值','Location','best'); grid on;
title(sprintf('LDA 分数分布 (AUC=%.3f)', res.auc));
xlabel('LDA score'); ylabel('窗数');

% (2) 最佳两特征散点
[~, ord] = sort(arrayfun(@(j) abs(res.w(j)), 1:numel(featNames)), 'descend');
fa = ord(1); fb = ord(min(2,numel(ord)));
subplot(2,2,2); hold on;
scatter(X(y==0,fa), X(y==0,fb), 18, [0.2 0.5 0.9], 'filled', 'MarkerFaceAlpha',0.6);
scatter(X(y==1,fa), X(y==1,fb), 18, [0.9 0.3 0.2], 'filled', 'MarkerFaceAlpha',0.6);
legend('normal','arc','Location','best'); grid on;
xlabel(featNames{fa},'Interpreter','none'); ylabel(featNames{fb},'Interpreter','none');
title('最具判别力的两特征');

% (3) 单特征 AUC 条形图
subplot(2,2,3);
aucs = arrayfun(@(j) col_auc(X(:,j), y), 1:numel(featNames));
[as, oa] = sort(aucs, 'descend');
barh(as(end:-1:1)); set(gca,'YTick',1:numel(featNames), ...
    'YTickLabel', featNames(oa(end:-1:1)), 'TickLabelInterpreter','none');
xlabel('单特征 AUC'); xlim([0.5 1]); grid on; title('各特征区分能力');

% (4) 混淆矩阵文字
subplot(2,2,4); axis off;
C = res.confusion;
txt = {
 sprintf('数据集: %s', tag), ...
 sprintf('总正确率: %.1f%%   平衡正确率: %.1f%%', 100*res.accuracy, 100*res.balancedAccuracy), ...
 sprintf('AUC: %.3f   分离度: %.2f', res.auc, res.separation), '', ...
 '混淆矩阵 (行=真实, 列=预测):', ...
 sprintf('            预测arc   预测normal'), ...
 sprintf('真实arc      %5d      %5d', C(1,1), C(1,2)), ...
 sprintf('真实normal   %5d      %5d', C(2,1), C(2,2)), '', ...
 sprintf('最佳单特征: %s (AUC=%.3f)', res.bestFeature.name, res.bestFeature.auc)};
text(0.02, 0.95, txt, 'VerticalAlignment','top', 'FontName','Courier', 'FontSize',10);
end

function a = col_auc(s, y)
pos = s(y==1); neg = s(y==0);
if isempty(pos)||isempty(neg), a = 0.5; return; end
all=[pos;neg]; [~,ord]=sort(all); r(ord)=1:numel(all);
a=(sum(r(1:numel(pos)))-numel(pos)*(numel(pos)+1)/2)/(numel(pos)*numel(neg));
a=max(a,1-a);
end
