function h = checked_surf(varargin)
  % Octave rejects complex-valued surface data, even when the FFT residual is negligible.
  for i = 1:numel(varargin)
    x = varargin{i};
    if isnumeric(x) && ~isreal(x)
      residual = max(abs(imag(x(:))));
      assert(residual < 1e-10 * max(1,max(abs(real(x(:))))));
      fprintf('Surface input %d maximum imaginary magnitude %.12g\n',i,residual);
      varargin{i} = real(x);
    end
  end
  h = surf(varargin{:});
end
