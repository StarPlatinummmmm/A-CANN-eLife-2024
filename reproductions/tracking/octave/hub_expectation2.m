function center = hub_expectation2(r)
  % Population-vector readout used by the Hub when the supplement's
  % expectation2 function is missing. This does not feed into the network.
  n = rows(r); pos = -pi + (0:n-1)' * (2*pi/n); basis = exp(1i*pos);
  center = [angle(sum(r,1)*basis),angle(sum(r,2).'*basis)];
end
