function c = xcorr(x,y)
  % Unscaled, full-lag correlation of equal-length real probe vectors.
  if nargin == 1, y=x; end
  assert(isvector(x) && isvector(y) && numel(x)==numel(y) && isreal(x) && isreal(y));
  c = conv(x(:),flipud(y(:)));
  if isrow(x), c=c.'; end
end
