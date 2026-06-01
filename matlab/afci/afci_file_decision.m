function report = afci_file_decision(fileIdx, y, score, thr, files)
% AFCI_FILE_DECISION  把窗级判决按文件投票汇总成文件级结论
%   返回结构体数组 report，每个元素一个文件，字段：
%     fileIdx, file(相对路径), material, trueLabel, predLabel,
%     arcWindowFrac(该文件被判 arc 的窗比例), misclassified
%   排序：错分的排前面，便于直接查看。

uf = unique(fileIdx);
n = numel(uf);
report = struct('fileIdx',{},'file',{},'material',{}, ...
                'trueLabel',{},'predLabel',{},'arcWindowFrac',{},'misclassified',{});

for i = 1:n
    sel = fileIdx == uf(i);
    tl  = mode(y(sel));
    frac = mean(score(sel) >= thr);
    pl  = double(frac >= 0.5);
    report(i).fileIdx       = uf(i);
    report(i).file          = files(uf(i)).relpath;
    report(i).material      = files(uf(i)).material;
    report(i).trueLabel     = tl;
    report(i).predLabel     = pl;
    report(i).arcWindowFrac = frac;
    report(i).misclassified = (tl ~= pl);
end

% 排序：错分优先，其次按真实标签
mis = [report.misclassified];
tl  = [report.trueLabel];
[~, ord] = sortrows([-double(mis(:)), tl(:)]);
report = report(ord);
end
