function [pks, locs] = findpeaks(data, varargin)
  % MATLAB's one-vector form used by the eLife supplement.
  prominence = 0;
  if ~isempty(varargin)
    assert(numel(varargin) == 2 && strcmpi(varargin{1}, 'MinPeakProminence'));
    prominence = varargin{2};
  end
  x = data(:);
  increasing = [false; diff(x) > 0];
  candidates = find(increasing);
  locs = [];
  for idx = candidates'
    right = idx;
    while right < numel(x) && x(right + 1) == x(idx)
      right = right + 1;
    end
    if right == numel(x) || ~(x(right + 1) < x(idx))
      continue;
    end
    if prominence > 0
      left_higher = find(x(1:idx-1) > x(idx), 1, 'last');
      right_higher = find(x(right+1:end) > x(idx), 1, 'first');
      if isempty(left_higher), left_higher = 1; end
      if isempty(right_higher), right_limit = numel(x); else, right_limit = right + right_higher; end
      base = max(min(x(left_higher:idx)), min(x(right:right_limit)));
      if x(idx) - base < prominence, continue; end
    end
    locs(end+1) = idx;
  end
  if iscolumn(data), locs = locs'; end
  pks = data(locs);
end
