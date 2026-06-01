function afci_print_summary(res_all, fileReport, perMat)
% AFCI_PRINT_SUMMARY  打印总体结论 + 文件级错分清单（便于喂回做实时调参）

fprintf('\n================ 总结 ================\n');
fprintf('合并全部材质: AUC=%.3f  平衡正确率=%.1f%%  分离度=%.2f\n', ...
    res_all.auc, 100*res_all.balancedAccuracy, res_all.separation);

% 分材质
fn = fieldnames(perMat);
for i = 1:numel(fn)
    r = perMat.(fn{i});
    fprintf('  材质[%s]: AUC=%.3f  平衡正确率=%.1f%%\n', r.tag, r.auc, 100*r.balancedAccuracy);
end

% 文件级
nFile = numel(fileReport);
nBad  = sum([fileReport.misclassified]);
fprintf('\n文件级判决: 共 %d 个文件，错分 %d 个 (%.1f%%)。\n', ...
    nFile, nBad, 100*nBad/max(1,nFile));

if nBad > 0
    fprintf('\n★ 错分文件清单（请把这些发我，用于实时调参）:\n');
    bad = fileReport([fileReport.misclassified]);
    for i = 1:numel(bad)
        tl = labStr(bad(i).trueLabel); pl = labStr(bad(i).predLabel);
        fprintf('  - [%s] 真实=%s 预测=%s (arc窗占比 %.0f%%) : %s\n', ...
            bad(i).material, tl, pl, 100*bad(i).arcWindowFrac, bad(i).file);
    end
else
    fprintf('✅ 所有文件均被正确分到 arc / normal，两类已完全分开。\n');
end

fprintf('\n下一步：若仍有错分或想进一步拉开间隔，把上面的清单、命令行里的\n');
fprintf('各特征 AUC、以及弹出的诊断图发给我，我据此调 afci_config.m 的参数。\n');
fprintf('======================================\n');
end

function s = labStr(v)
if v==1, s='arc'; else, s='normal'; end
end
