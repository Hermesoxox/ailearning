function ok = afci_write_features(path, X, y, material, fileIdx, featNames)
% AFCI_WRITE_FEATURES  把特征矩阵 + 标签 + 材质 + 文件号写成 CSV（无工具箱依赖）
ok = false;
fid = fopen(path, 'w');
if fid < 0, return; end
c = onCleanup(@() fclose(fid));

% 表头
hdr = featNames;
hdr = [hdr, {'label','material','fileIdx'}];
fprintf(fid, '%s', hdr{1});
fprintf(fid, ',%s', hdr{2:end});
fprintf(fid, '\n');

% 数据行
for i = 1:size(X,1)
    fprintf(fid, '%.8g', X(i,1));
    if size(X,2) > 1
        fprintf(fid, ',%.8g', X(i,2:end));
    end
    fprintf(fid, ',%d,%s,%d\n', y(i), material{i}, fileIdx(i));
end
ok = true;
end
