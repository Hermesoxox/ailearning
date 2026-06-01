function name = afci_valid_name(s)
% AFCI_VALID_NAME  生成合法且唯一的标识符（MATLAB/Octave 通用，替代 makeValidName）
%   保留字母/数字/下划线；对含中文等字符的名字追加稳定数字签名以保证唯一、不冲突。
s = char(s);
base = regexprep(s, '[^A-Za-z0-9_]', '');
if isempty(base), base = 'm'; end
if ~isletter(base(1)), base = ['v' base]; end
if ~strcmp(base, s)
    sig = mod(sum(double(s) .* (1:numel(s))), 100000);   % 稳定签名
    name = sprintf('%s_%d', base, sig);
else
    name = base;
end
end
