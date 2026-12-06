function out = real_ifft(x,varargin)
  raw = ifft(x,varargin{:});
  persistent calls = 0;
  if mod(calls,1000) == 0
    residual = max(abs(imag(raw(:))));
    assert(residual < 1e-10 * max(1, max(abs(real(raw(:))))));
  end
  calls = calls + 1;
  out = real(raw);
end
