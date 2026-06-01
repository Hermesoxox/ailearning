function tf = afci_has(s, key)
% AFCI_HAS  子串包含判断（MATLAB / Octave 通用，替代 contains）
%   s, key 均为 char。大小写敏感由调用方自行 lower 处理。
tf = ~isempty(strfind(char(s), char(key))); %#ok<STREMP>
end
